# AI issue #7 evidence

**Latest production-diagnostics smoke: PASS (2/2), with historical intermittent failures retained.** [New logging evidence](diagnostic-logging-results.md). Prior current-worktree-key rerun timed out at30s for both RAG/Agent. [Previous local-key rerun](local-key-results.md). Initial run recorded RAG timeout and Agent503. [Overall results](results.md) / [Historical Task5 run](task5-results.md). Offline success is not cloud acceptance.

**Current policy: approved v0.5, Gemini only.** Former Task3 fallback adapters are cancelled. Task1/2 records describe their historical commits; current adjustment supersedes their multi-provider policy.

- [Task 4 results](task4-results.md): default RAG/Agent Gemini integration with offline source/scope/error verification.
- [Gemini-only adjustment](gemini-only-results.md): current session policy, tests and audit comparison.

- [Task 1 results](task1-results.md): request-local fallback session and active LLM budget; approved v0.4.
- [Task 2 results](task2-results.md): Gemini SDK adapter, serialization and local elapsed-deadline verification.
- [Dependency audit](task1-dependency-audit.json): installed baseline dependency advisories.

Task3 is cancelled; Tasks1–2, the policy adjustment and Task4 service integration are complete offline. Task5 tests/environment/handover are prepared; earlier real smoke failed, while the latest run with production diagnostics passed. Latency variability and real Backend/DB integration remain limitations; no release approval is claimed. The latest live success is limited to synthetic fixtures; no deployment readiness is claimed. Raw logs are retained locally under ignored `raw/`; secrets are excluded.
