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

The only declared function is `search_board_documents(query)`. Board scope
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

## Integration still pending

On `feat/ai-tool-calling-groq` at base HEAD
`580ecc30abd88c0323a2d8047bb0eacbb5bba432`, `src/retrieval/dense.py` already
implements `search_by_text` and returns `RetrievedChunk` objects. The bridge from
the tool contract to this implementation is still pending: implement
`Retriever.search` by calling
`search_by_text(query, board_id=board_id, top_k=top_k)` and projecting only
`board_id`, `document_id`, `chunk_id`, `content`, and nullable `page_number`
into `EvidenceChunk`. Do not forward retrieval-only fields such as `storage_key`
or ranking metadata. The runner continues to validate every returned Board before
sending evidence. Acceptance against the real database and embedding/retrieval
pipeline has not been completed; fake-retriever tests do not establish it.

`src/main.py` currently exposes only `/health`. End-to-end acceptance awaits
the internal Express/Python route, DTO and authentication/Board authorization
contract, plus Backend lookup of `document_id` for opening the source with
access checks and page location. Model/fake-retriever tests do not constitute
Express → Python → retrieval → model → source-opening acceptance.
