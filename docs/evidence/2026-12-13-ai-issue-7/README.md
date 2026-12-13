# AI issue #7 evidence

**Live acceptance BLOCKED:** latest current-worktree-key rerun timed out at30s for both RAG/Agent. [Latest rerun](local-key-results.md). Initial run recorded RAG timeout and Agent503. [Overall results](results.md) / [Task5 evidence](task5-results.md). Offline success is not cloud acceptance.

**Current policy: approved v0.5, Gemini only.** Former Task3 fallback adapters are cancelled. Task1/2 records describe their historical commits; current adjustment supersedes their multi-provider policy.

- [Task 4 results](task4-results.md): default RAG/Agent Gemini integration with offline source/scope/error verification.
- [Gemini-only adjustment](gemini-only-results.md): current session policy, tests and audit comparison.

- [Task 1 results](task1-results.md): request-local fallback session and active LLM budget; approved v0.4.
- [Task 2 results](task2-results.md): Gemini SDK adapter, serialization and local elapsed-deadline verification.
- [Dependency audit](task1-dependency-audit.json): installed baseline dependency advisories.

Task3 is cancelled; Tasks1–2, the policy adjustment and Task4 service integration are complete offline. Task5 tests/environment/handover are prepared; real smoke was attempted and failed, so live acceptance remains blocked. No live cloud success or deployment readiness is claimed here. Raw logs are retained locally under ignored `raw/`; secrets are excluded.
