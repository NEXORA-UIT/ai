# Gemini timeout investigation — findings and proposal

Investigated on commit `739e74f`. Runtime/model/timeout have not been changed. This is a diagnostic draft; no implementation of the proposed logging or new timeout/model policy is approved here. [Sanitized measurements](timeout-diagnosis.json).

## What is established

Both RAG and Agent share the Gemini session. Their failed requests were still awaiting the first model invocation at the active30s deadline, which cancelled the SDK coroutine. Agent had zero tool calls, so those particular Agent failures were not caused by Board queries, retrieval or later multi-call history. RAG used supplied synthetic evidence, not a live database.

A persistent missing-key/unsupported-model/broken-SDK condition is not supported by the evidence: the same configured key and Hydrogen/MEDIUM produced successful real generation and verified sources/card references. The SDK timeout is correctly expressed in milliseconds and configured once; the cumulative budget is in seconds. No automatic retries or fallback were added.

| Experiment, unchanged Hydrogen/MEDIUM/30s | Actual outcome |
| --- | --- |
| Minimal SDK JSON request with phase timings | Completed2.922s; HTTP200; TCP/TLS complete0.766s |
| Exact service smoke with diagnostic hooks | 2passed14.19s: RAG3.781s, Agent10.313s; returned modelHydrogen, verified citation/card |
| Exact service smoke without diagnostic hooks | 1passed/1failed57.57s: RAG26.688s with verified citation; Agent30.031s model_timeout, zero tools |
| One Agent-only phase follow-up | 1passed8.05s; Agent7.969s, two successful model calls and one card tool |

The same RAG fixture ranged from3.781s to26.688s; Agent could complete7.969–10.313s or exceed30s before a tool. This is intermittent latency in the LLM invocation, not proof that30s is always insufficient or that the code always hangs.

Successful phase traces show small requests (roughly2–6KB), quick setup/send, and HTTP200 replies; response-header waits in those successful requests were roughly2–4s. SDK clients with and without hooks use the same HTTPX backend, timeout30000ms, attempts1, trust_env and redirect setting. No proxy variables were set in the inspected process or network override assignments in the private env. The tracing run did not select another model, thinking level or timeout.

## What is not established

The network phases of the earlier failing calls were not recorded. Therefore we cannot conclusively distinguish Google queueing/reasoning/temporary service delay from an intermittent network/return-path delay. Earlier HTTP503 supports a temporary upstream problem, but does not prove overload caused every timeout. Current successful phase traces do not retrospectively prove where an old failed call waited. Timing alone does not establish a rate-limit/quota or invalid-key cause.

One successful instrumented run is not sufficient to call the issue stable: the uninstrumented control reproduced Agent timeout. Preserve all failed runs. Real Backend/DB/Tika integration remains outside these synthetic-source measurements.

## Proposed next step, before any model/timeout change

Keep Hydrogen/MEDIUM and the30s active budget initially. Add optional sanitized timing diagnostics per LLM attempt: client setup, connect/TLS, request sent, response headers/body completion, cancellation/HTTP status and remaining budget. Do not log keys, headers, prompts, answers or native signatures. Capture a failed request's phases before choosing a performance change. The existing controlled error/no automatic retry behavior remains appropriate to the approved policy.

No runtime diagnostics are implemented by this investigation. If evidence later supports a model/profile/timeout change, obtain user approval first. Increasing the LLM budget also requires reconciling the Agent40s outer bound and Backend/Frontend60s handover; a larger LLM number alone is not a complete solution.

Reference checks: [Google Hydrogen guide](https://docs.cloud.google.com/gemini/platform/models/guides/gemini-4-hydrogen), [Google SDK transport](https://github.com/googleapis/python-genai/blob/main/google/genai/_api_client.py). The installed2.34 SDK and the actual traces, not web latency claims, provide the measurements above.
