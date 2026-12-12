# Tool Calling v1 model adapter

`GroqResponsesModel` calls `https://api.groq.com/openai/v1/responses` and implements
the existing synchronous `Model.complete`
contract using `httpx`, which is already a project dependency. Set process
environment variables `GROQ_API_KEY`, `GROQ_MODEL`, and optionally
`GROQ_TIMEOUT_SECONDS` (default 20). No `.env` file is loaded automatically.
The example creates and closes an adapter for one invocation:

```python
from src.agent.groq_model import GroqResponsesModel
from src.agent.runner import RequestContext, run

with GroqResponsesModel.from_env() as model:
    result = run(question, RequestContext(request_id, authorized_board_id),
                 model=model, retriever=retriever)
```

An adapter may also be reused for sequential or concurrent `run` invocations.
Only the HTTP client is shared: each runner keeps its own messages and opaque
provider output items (including reasoning) in memory. The adapter serializes
only the history supplied by that invocation; it holds no conversation state.
Close the adapter only after all invocations using its HTTP client have finished.

The legacy retriever-only runner declares `search_board_documents(query)`.
The default service registry also declares `get_board_summary()` and
`search_board_cards(...)` when a Board provider is configured. Board scope
comes from `RequestContext`, never from model arguments. Responses uses
`function_call` and `function_call_output`, linked by the unchanged `call_id`.
Full output items, including plain-text reasoning, are replayed in memory.
Groq Responses is stateless; no server-side conversation state is used. Function
`strict=false` is explicit; no Structured Outputs response format is configured.
The runner rejects multiple tool calls before retrieval. The adapter omits
`parallel_tool_calls`, `include` and `store`; the runner keeps the full conversation
in memory for the next model call within that run. Runner validation still applies.

Completed text and calls become `ModelReply`. Interrupted/incomplete output
raises `ModelIncompleteError` and runner returns `model_incomplete` without
dispatching partial calls or returning drafts. Request timeouts return
`model_timeout`; HTTP, transport, refusal and malformed provider replies return
`model_error`. Errors contain fixed codes, with no payload/key logging and no
automatic retries. The HTTP timeout bounds network inactivity per operation;
runner deadlines still reject late results and do not cancel an active request.

Official protocol references:
- [Groq Responses API](https://console.groq.com/docs/responses-api)
- [Groq tool use](https://console.groq.com/docs/tool-use/overview)

## Verification

Offline tests exercise actual HTTP request serialization through MockTransport,
the runner and fake retrieval, including both sides of `call_id`, citation
mapping, empty subsequent results, provider failures and interrupted responses.
Concurrent regression tests share one adapter between two Boards with the same
question and `call_id`, distinct reasoning and distinct evidence. Both execution
orders must preserve each Board's own reasoning, call and tool output without
including the other Board's data.

```powershell
python -m pytest tests/agent/test_runner.py tests/agent/test_groq_model.py
python -m ruff check src/agent tests/agent
python -m ruff format --check src/agent tests/agent
```

To opt into a real model request, supply valid `GROQ_API_KEY` and
`GROQ_MODEL` in the environment, then run:

```powershell
$env:GROQ_API_KEY = 'YOUR_GROQ_API_KEY'
$env:GROQ_MODEL = 'openai/gpt-oss-20b'
$env:GROQ_TIMEOUT_SECONDS = '20'
$env:NEXORA_RUN_MODEL_SMOKE = '1'
python -m pytest tests/agent/test_groq_model.py -k live_model -v -s
Remove-Item Env:NEXORA_RUN_MODEL_SMOKE
```

These are PowerShell process environment variables; filling `.env.example` alone
does not configure the running adapter. Use the full key saved when it was
created, not the masked value shown in the Groq console.

The smoke test uses a synthetic document and fake retriever, not production data.
On success, it prints tool-call and citation counts. On failure, it reports the
runner reason, a fixed provider error code, optional HTTP status, and retrieval
call count. Response bodies and credentials are never included. Adapter fields
`last_error_code` and `last_http_status` expose these session diagnostics without
changing the runner's public result contract.
These fields describe the latest adapter operation and are not request-local
diagnostics when the adapter is shared concurrently; use each run's result for
its failure classification.

## Existing service and evidence flow

`HybridSearchRetriever` in `src/agent/retriever.py` implements `Retriever.search`
using the Board-scoped hybrid `search_documents` pipeline (dense/BM25, fusion
and reranking). It projects only `board_id`, `document_id`, `chunk_id`, `content`
and nullable `page_number` into `EvidenceChunk`; storage keys and ranking metadata
are excluded.

`chat_with_agent` builds a default registry when a Board provider is available.
`BACKEND_INTERNAL_URL` selects the HTTP provider and requires
`INTERNAL_SERVICE_KEY`; `BACKEND_INTERNAL_TIMEOUT_SECONDS` defaults to 10 seconds.
It calls `/api/v1/internal/boards/{board_id}/summary` and
`/api/v1/internal/boards/{board_id}/cards/search` with `X-Internal-Service-Key`.
Without that URL, `DATABASE_URL` selects the direct PostgreSQL Board provider.
Without either provider, document queries use the legacy retriever-only path.

The runner owns evidence for each request. It validates document scope, deduplicates
document/chunk identities, applies the cumulative `max_chunks` and
`max_context_chars` document-content budgets, and only then serializes the accepted
chunks and citation mappings. A duplicate document is not sent again or charged
again; earlier `[S1]` labels remain valid. If no returned chunk fits and there is
no earlier document evidence, the run stops with `insufficient_evidence` /
`context_budget` before another model request. Card identities retain their
request-wide `[C1]` labels and first supplied snapshots across searches; duplicate
cards are emitted once per search result. Card search limits remain separate from
the document chunk budget.

Summary arguments are validated before invoking the provider. Both the HTTP
provider and default summary handler normalize and check the returned Board UUID;
a foreign or invalid summary returns `evidence_scope_error` through `RunResult`
before another model call. Registry document scope errors also return that result
instead of escaping the runner. Malformed document metadata keeps the legacy
`retrieval_error` classification. PostgreSQL searches, list counts and overdue
counts require both the Card and its List to belong to the authorized Board.

`src/main.py` registers the internal `POST /v1/agent/chat` route alongside health,
document, search and answer routes. Chat requires the configured
`AI_SERVICE_API_KEY` bearer credential. Express must authorize the user for the
Board before calling this internal boundary. The response DTO includes fixed
status/reason codes, the answer, document citations and referenced card IDs/titles.
Provider resources created by the service are closed after the request; injected
providers remain owned by their caller.

## Acceptance still pending

Offline tests cover the default registry/service, actual model HTTP serialization
through MockTransport, citation/card mapping and rejection of foreign summary
responses. `tests/agent/test_postgres_board_scope.py` additionally exercises the
real provider against a disposable `nexora_ai_retrieval_test` database selected by
`TEST_BOARD_DATABASE_URL`; it owns a unique schema containing two Boards and
intentionally mismatched Card/List foreign keys, then removes that schema.

These tests do not establish live Express → FastAPI → provider → model →
source-opening acceptance. The actual Backend card JSON contract and Board
filtering, public user authorization, network behavior, archive/concurrency races,
embedding/retrieval against live data and access-checked document/card opening
still require integration acceptance. Do not treat mock HTTP tests or the isolated
PostgreSQL fixture as acceptance of the shared project database or live Backend.
