# AI Issue #9 — GitHub Read-Only Tools Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add Board-scoped read-only GitHub tools (`github_get_repo_overview`, `github_read_file`, `github_get_recent_activity`), verified `[G#]` citations, defense-in-depth filtering, dynamic activation (`github_enabled` + Backend discovery), and `8/6/60s` + `45s` + `thinking_level="low"` runtime bounds when GitHub tools are active.

**Architecture:** Modular extension following PR #5's provider/tool split (`github_provider.py` -> `http_github_provider.py` -> `github_tools.py`), dynamically registered into `ToolRegistry` inside `src/agent/service.py`. Verified `[G#]` evidence integrates cleanly into `ToolExecutionResult`, `runner.py` (`_RequestEvidence`), and `AgentChatResponse` without breaking existing Board/KB callers.

**Tech Stack:** Python 3.12, FastAPI, Pydantic v2, `httpx`, Pytest (`MockTransport`), Ruff (`line-length = 88`), `uv`.

**Spec:** `docs/superpowers/specs/2026-12-19-ai-issue-9-github-tools-design.md`

## Global Constraints

- Header for AI → Backend internal calls: `X-Internal-Service-Key: <INTERNAL_SERVICE_KEY>`, `Accept: application/json`, `follow_redirects=False`, timeout `BACKEND_INTERNAL_TIMEOUT_SECONDS` (default `10.0s`).
- Gemini-only LLM, no fallback provider, no automatic retry/backoff.
- Dynamic bounds **only** when GitHub tools are active (`has_github_tools=True`): `Limits(max_model_calls=8, max_tool_calls=6, max_seconds=60.0, max_context_chars=24_000)`, `LlmBudget(45.0)`, `thinking_level="low"`. Inactive Boards & RAG `/v1/answer` keep `5/3/40.0s`, `max_context_chars=12_000`, `30.0s`, `"medium"`.
- In `src/api/agent.py`: map `PermissionError` (from `github_enabled=True` discovery `401/403`) to `HTTP 502` (`"GitHub integration authentication failed"`), never leaking secrets or raw bodies.
- File content cap: `MAX_GITHUB_FILE_CHARS = 12_000`; `github_get_recent_activity` default `limit=20` (`1 <= limit <= 50`).
- Zero secrets/tokens/raw HTTP bodies in logs, tool errors, or LLM context.
- Ruff `line-length = 88`, `select = ["E", "F", "I", "B", "UP"]`; product code/messages in English, GitHub comments/specs/plans/handovers in Vietnamese.

## Review Focus

1. **Unicode / encoded / mixed-case traversal paths (`.ENV`, `src/../.env`, `src\\..\\.git\\config`, null-byte `%00`):** path validator must normalize slashes, check case-insensitively on every path segment, reject `..`, leading `/`, Windows drive prefixes, and control chars before hitting HTTP.
2. **Backend returns an activity item or file whose `repository` is outside the Board's active allowlist:** tool layer must drop out-of-allowlist activity items and raise `EvidenceScopeError` on mismatched `board_id` so cross-board repo data never reaches the model.
3. **Model only calls a GitHub tool (zero `search_board_documents` calls) and cites `[G1]`:** `runner.py` must NOT reject with `invalid_citation` via the legacy `if tools_executed == {TOOL_NAME}:` guard, and must reject hallucinated `[G9]` or empty label-only answers.
4. **Prompt injection inside source code / commit title containing `[S1]` or fake tool instructions:** tool outputs must wrap content as untrusted data and keep fake labels out of `doc_evidence` / `card_evidence` / `github_evidence` (and runner rejects unknown labels).
5. **Discovery `401/403` vs `404/timeout` behavior:** `github_enabled=None` logs sanitized warning and continues Board/KB chat on any discovery failure (`401/403/404/5xx/timeout/connect`), whereas `github_enabled=True` raises `PermissionError` on `401/403` and degrades cleanly on `404/5xx/timeout/connect`.

---

## File Structure

- Create: `src/agent/github_provider.py` — dataclasses, `GitHubToolError`, `GitHubDataProvider` Protocol.
- Create: `src/agent/http_github_provider.py` — `HttpGitHubDataProvider` over `httpx.Client` (`X-Internal-Service-Key`).
- Create: `src/agent/github_tools.py` — 3 tool names/schemas, validators, path/binary/secret/truncation filters, `GitHubEvidence`, formatters.
- Modify: `src/agent/tool_registry.py` — add `evidence_github: tuple[GitHubEvidence, ...] = ()` to `ToolExecutionResult`.
- Modify: `src/agent/runner.py` — add `GitHubReference`, `RunResult.github_references`, `_RequestEvidence.add_github(...)`, `[G#]` validation, `_INSTRUCTIONS` update.
- Modify: `src/providers/llm/factory.py` — add optional `thinking_level: str = "medium"`, `budget_seconds: float = 30.0` to `create_llm_session(...)`.
- Modify: `src/agent/service.py` — resolve `GitHubDataProvider`, discovery gating (`github_enabled`), register 3 tools into `ToolRegistry`, apply `8/6/60s` + `45s` + `low` when active, close client in `finally`.
- Modify: `src/api/schemas.py` & `src/api/agent.py` — add `AgentChatRequest.github_enabled: bool | None = None`, `AgentGitHubReference`, `AgentChatResponse.github_references`, forward `github_enabled` to `chat_with_agent`.
- Tests: `tests/agent/test_http_github_provider.py`, `tests/agent/test_github_tools.py`, `tests/agent/test_github_runner_integration.py`, updates in `tests/providers/llm/test_factory.py`, `tests/agent/test_service.py`, `tests/api/test_agent.py`.
- Docs: `docs/evidence/2026-12-19-ai-issue-9/results.md`, `docs/handovers/2026-12-19-ai-issue-9-backend.md`.

---

### Task 1: GitHub Provider Contracts & HTTP Client

**Files:**
- Create: `src/agent/github_provider.py`
- Create: `src/agent/http_github_provider.py`
- Test: `tests/agent/test_http_github_provider.py`

**Interfaces:**
- Consumes: `src.agent.tools.check_board_scope`, `src.agent.tools.EvidenceScopeError`.
- Produces:
  - `GitHubToolError(code: str, safe_message: str)` (subclass of `RuntimeError`)
  - `GitHubRepoSummary(repository: str, default_branch: str, webhook_status: str, is_active: bool, last_synced_at: str | None = None)`
  - `GitHubTreeEntry(path: str, type: str)`
  - `GitHubRepoOverview(board_id: str, repository: str, branch: str, path: str, truncated: bool, entries: tuple[GitHubTreeEntry, ...])`
  - `GitHubFileSlice(board_id: str, repository: str, branch: str, path: str, content: str, start_line: int | None = None, end_line: int | None = None, truncated: bool = False, url: str | None = None)`
  - `GitHubActivityItem(repository: str, kind: str, identifier: str, title: str, author: str | None = None, branch: str | None = None, state: str | None = None, url: str | None = None, timestamp: str | None = None)`
  - `GitHubActivityResult(board_id: str, repository: str | None, items: tuple[GitHubActivityItem, ...])`
  - `GitHubDataProvider` Protocol: `list_active_repos(board_id)`, `get_repo_tree(board_id, repo, path="")`, `read_repo_file(board_id, repo, path, start_line=None, end_line=None)`, `get_recent_activity(board_id, repo=None, limit=20)`
  - `HttpGitHubDataProvider(base_url, service_key, timeout_seconds=None, transport=None)` with `close()` and context manager support.

- [ ] **Step 1: Write failing tests in `tests/agent/test_http_github_provider.py`**
  - Cover `X-Internal-Service-Key` header, `follow_redirects=False`, `LOCAL_SKIPPED` active repo filtering (dropping `is_active=False`), `tree`/`file`/`activity` query parameters, HTTP error mapping (`401/403 -> revoked`, `404 -> not_found`, `413 -> file_too_large`, `429 -> rate_limit`, timeout -> `timeout`, `500`/connect/invalid JSON -> `unavailable`), wrong `board_id` raising `EvidenceScopeError` (never swallowed), and secret/raw-body exclusion from error messages.
- [ ] **Step 2: Run pytest to verify RED**
  - Run: `uv run --locked pytest -m "not database" tests/agent/test_http_github_provider.py -q`
  - Expected: FAIL (`ModuleNotFoundError: src.agent.github_provider`).
- [ ] **Step 3: Implement `src/agent/github_provider.py` and `src/agent/http_github_provider.py`**
  - Reuse `check_board_scope(data.get("board_id"), board_id)` on every response.
  - Validate `base_url` and `service_key` are non-empty strings; reuse `BACKEND_INTERNAL_TIMEOUT_SECONDS` (default `10.0`).
- [ ] **Step 4: Run pytest + ruff to verify GREEN**
  - Run: `uv run --locked ruff format src/agent/github_provider.py src/agent/http_github_provider.py tests/agent/test_http_github_provider.py; uv run --locked ruff check .; uv run --locked pytest -m "not database" tests/agent/test_http_github_provider.py -q`
  - Expected: All checks passed, all tests pass.
- [ ] **Step 5: Commit**
  - `git add src/agent/github_provider.py src/agent/http_github_provider.py tests/agent/test_http_github_provider.py`
  - `git commit -m "feat(agent): add GitHubDataProvider protocol and HTTP internal client"`

---

### Task 2: GitHub Tools, Defense-in-Depth Filters & Secret Redaction

**Files:**
- Create: `src/agent/github_tools.py`
- Test: `tests/agent/test_github_tools.py`

**Interfaces:**
- Consumes: dataclasses and `GitHubToolError` from `src.agent.github_provider`.
- Produces:
  - Constants: `GITHUB_OVERVIEW_TOOL_NAME = "github_get_repo_overview"`, `GITHUB_READ_FILE_TOOL_NAME = "github_read_file"`, `GITHUB_ACTIVITY_TOOL_NAME = "github_get_recent_activity"`, `MAX_GITHUB_FILE_CHARS = 12_000`, `DEFAULT_GITHUB_ACTIVITY_LIMIT = 20`, `MAX_GITHUB_ACTIVITY_LIMIT = 50`.
  - `GitHubEvidence(repository: str, kind: str, identifier: str | None = None, path: str | None = None, url: str | None = None, title: str | None = None)` (frozen dataclass).
  - Helpers: `validate_safe_repo_path(path: str) -> str`, `is_forbidden_repo_path(path: str) -> bool`, `redact_secrets(text: str) -> str`, `resolve_allowed_repo(requested_repo: str | None, allowlist: tuple[str, ...]) -> str`.
  - Tool schema builders: `github_overview_tool_schema()`, `github_read_file_tool_schema()`, `github_activity_tool_schema()`.
  - Arg validators: `validate_overview_args(arguments: str)`, `validate_read_file_args(arguments: str)`, `validate_activity_args(arguments: str)`.
  - Formatters returning `formatted_text: str` (accepting `labels: Sequence[str] | None = None` so `runner.py` injects verified `[G1]..[Gn]` labels directly without placeholder substitution or injection risk): `format_repo_overview(overview, *, labels=None)`, `format_file_slice(file_slice, *, labels=None)`, `format_activity_result(result, *, allowlist, labels=None)`, plus `format_github_tool_error(error: GitHubToolError) -> str`.
  - Note: `github_tools.py` runs `redact_secrets`, binary check, `MAX_GITHUB_FILE_CHARS` truncation, and forbidden-path filtering **before** emitting `content`, and wraps every formatted output with an explicit untrusted-data header.

- [ ] **Step 1: Write failing tests in `tests/agent/test_github_tools.py`**
  - Cover forbidden paths (`.env`, `.ENV.local`, `../secret`, `src\\..\\.git\\config`, `/etc/passwd`, `C:/secret`, `a/.git/config`, `node_modules/pkg/index.js`, `dist/app.js`, `build/out.js`, `.next/cache`, `coverage/lcov`, `cert.pem`, `priv.key`, `store.p12`, `cert.pfx`, `id_rsa`, `id_ed25519`, NUL byte/control chars).
  - Cover binary content rejection (`"\x00"` -> `binary_file`), `12_000` char truncation setting `truncated=True`, and secret redaction (`ghp_...`, `github_pat_...`, `AIza...`, `sk-...`, `Bearer ...`, `-----BEGIN ... PRIVATE KEY-----`).
  - Cover `resolve_allowed_repo` (single repo default, multi-repo requires explicit `repo`, out-of-allowlist raises `GitHubToolError("repo_not_allowed", ...)`).
  - Cover `validate_activity_args` (`limit` default `20`, `0`/`51`/bool rejected) and `validate_read_file_args` (`start_line >= 1`, `end_line >= start_line`).
  - Cover `format_activity_result` filtering out items whose `repository` is not in the allowlist and wrapping output as untrusted data.
- [ ] **Step 2: Run pytest to verify RED**
  - Run: `uv run --locked pytest -m "not database" tests/agent/test_github_tools.py -q`
  - Expected: FAIL (`ModuleNotFoundError: src.agent.github_tools`).
- [ ] **Step 3: Implement `src/agent/github_tools.py`**
  - Keep validators pure and deterministic; never leak raw token matches in redacted output.
  - Note `format_github_tool_error` emits `json.dumps({"error": err.code, "message": err.safe_message})`.
- [ ] **Step 4: Run pytest + ruff to verify GREEN**
  - Run: `uv run --locked ruff format src/agent/github_tools.py tests/agent/test_github_tools.py; uv run --locked ruff check .; uv run --locked pytest -m "not database" tests/agent/test_github_tools.py -q`
  - Expected: All checks passed, all tests pass.
- [ ] **Step 5: Commit**
  - `git add src/agent/github_tools.py tests/agent/test_github_tools.py`
  - `git commit -m "feat(agent): add GitHub read-only tool schemas, path/secret filters, and formatters"`

---

### Task 3: Verified `[G#]` Citations in ToolRegistry & Runner

**Files:**
- Modify: `src/agent/tool_registry.py`
- Modify: `src/agent/runner.py`
- Test: `tests/agent/test_github_runner_integration.py`

**Interfaces:**
- Consumes: `GitHubEvidence` from `src.agent.github_tools`.
- Produces:
  - `ToolExecutionResult.evidence_github: tuple[GitHubEvidence, ...] = ()`
  - `GitHubReference(label: str, repository: str, kind: str, identifier: str | None = None, path: str | None = None, url: str | None = None, title: str | None = None)`
  - `RunResult.github_references: tuple[GitHubReference, ...] = ()`
  - `_RequestEvidence.add_github(items: tuple[GitHubEvidence, ...], formatter: Callable[[Sequence[str]], str]) -> str` (assigns `[G1]`, `[G2]`... deduplicated by `(repository, kind, path or identifier or "")`, keeps original label on repeated lookups, then invokes `formatter(labels)` so untrusted source code can never collide with template placeholders).

- [ ] **Step 1: Write failing tests in `tests/agent/test_github_runner_integration.py`**
  - Cover GitHub-only query citing `[G1]` returns `status="answered"` and populated `github_references` (does NOT fail the legacy `tools_executed == {TOOL_NAME}` rule).
  - Cover duplicate `[G1]` references deduplicate cleanly and keep stable label across repeated tool calls.
  - Cover hallucinated `[G9]` returns `status="invalid_citation"`.
  - Cover prompt injection inside file content attempting to emit `[S1]` or alter tool permissions cannot fabricate citations or bypass `EvidenceScopeError` (wrong `board_id` stops immediately with `status="evidence_scope_error"`).
- [ ] **Step 2: Run pytest to verify RED**
  - Run: `uv run --locked pytest -m "not database" tests/agent/test_github_runner_integration.py -q`
  - Expected: FAIL (`ImportError` / missing `github_references` / `evidence_github`).
- [ ] **Step 3: Implement updates in `src/agent/tool_registry.py` and `src/agent/runner.py`**
  - Update `_INSTRUCTIONS` with concise GitHub citation (`[G1]`) and untrusted-data rules.
  - Keep `RunResult.github_references` default `()` so all existing tests stay backward-compatible.
- [ ] **Step 4: Run pytest + ruff to verify GREEN**
  - Run: `uv run --locked ruff format src/agent/tool_registry.py src/agent/runner.py src/agent/github_tools.py tests/agent/test_github_runner_integration.py; uv run --locked ruff check .; uv run --locked pytest -m "not database" tests/agent/ -q`
  - Expected: All checks passed, all agent tests pass.
- [ ] **Step 5: Commit**
  - `git add src/agent/tool_registry.py src/agent/runner.py src/agent/github_tools.py tests/agent/test_github_runner_integration.py`
  - `git commit -m "feat(agent): support verified [G#] GitHub citations in tool runner"`

---

### Task 4: Dynamic Gating, Bounds (`8/6/60s`, `45s`, `low`), Service Wiring & HTTP API

**Files:**
- Modify: `src/providers/llm/factory.py`
- Modify: `src/agent/service.py`
- Modify: `src/api/schemas.py`
- Modify: `src/api/agent.py`
- Test: `tests/providers/llm/test_factory.py`
- Test: `tests/agent/test_service.py`
- Test: `tests/api/test_agent.py`

**Interfaces:**
- Consumes: Tasks 1–3.
- Produces:
  - `create_llm_session(*, clock=monotonic, provider=None, thinking_level="medium", budget_seconds=30.0) -> RequestLlmSession`
  - `build_default_tool_registry(retriever, board_provider=None, *, github_provider=None, github_repos=()) -> ToolRegistry`
  - `chat_with_agent(..., github_enabled: bool | None = None, github_provider: GitHubDataProvider | None = None) -> RunResult`
  - `AgentChatRequest.github_enabled: bool | None = None`
  - `AgentGitHubReference(label, repository, kind, identifier=None, path=None, url=None, title=None)`
  - `AgentChatResponse.github_references: list[AgentGitHubReference] = Field(default_factory=list)`

- [ ] **Step 1: Write failing tests across `test_factory.py`, `test_service.py`, `test_agent.py`**
  - `test_factory.py`: verify `thinking_level="low"` & `budget_seconds=45.0` forwarded, defaults stay `"medium"` & `30.0`.
  - `test_service.py`:
    - `github_enabled=False` skips `list_active_repos`, does not register `github_*`, keeps `Limits(5, 3, 40.0)`, `30.0s`, `"medium"`.
    - `github_enabled=None` with `404`/timeout/`401` logs sanitized warning, skips `github_*`, runs Board/KB chat normally.
    - `github_enabled=True` with `401/403` (`revoked`) raises `PermissionError`; with `404`/timeout degrades cleanly.
    - Active repo (`LOCAL_SKIPPED` or `ACTIVE`) registers all 3 `github_*` tools, uses `Limits(8, 6, 60.0)`, `budget_seconds=45.0`, `thinking_level="low"`, closes auto-created HTTP provider in `finally`.
    - Empty active repo list keeps defaults (`5/3/40.0`, `30.0`, `"medium"`) and omits `github_*`.
    - Tool execution errors (`revoked`, `not_found`, `rate_limit`, `timeout`, `file_too_large`) return safe JSON tool payload (do NOT abort turn).
  - `test_agent.py`: verify `github_enabled` forwarded, `github_references` serialized in JSON response, backward-compatible when omitted (`[]`).
- [ ] **Step 2: Run pytest to verify RED**
  - Run: `uv run --locked pytest -m "not database" tests/providers/llm/test_factory.py tests/agent/test_service.py tests/api/test_agent.py -q`
  - Expected: FAIL (`TypeError` for unexpected kwargs / missing `github_references`).
- [ ] **Step 3: Implement updates in `factory.py`, `service.py`, `api/schemas.py`, `api/agent.py`**
  - Validate `github_provider` creation only when `BACKEND_INTERNAL_URL` + `INTERNAL_SERVICE_KEY` are configured (and `github_enabled is not False`).
  - Keep `board_provider is None` working even when `github_provider` has active repos (do not require `board_provider` for `build_default_tool_registry` if `github_repos` non-empty).
- [ ] **Step 4: Run pytest + ruff to verify GREEN**
  - Run: `uv run --locked ruff format src/providers/llm/factory.py src/agent/service.py src/api/schemas.py src/api/agent.py tests/providers/llm/test_factory.py tests/agent/test_service.py tests/api/test_agent.py; uv run --locked ruff check .; uv run --locked pytest -m "not integration and not cloud and not real_model and not database" tests/providers/ tests/agent/ tests/api/test_agent.py -q`
  - Expected: All checks passed, all tests pass.
- [ ] **Step 5: Commit**
  - `git add src/providers/llm/factory.py src/agent/service.py src/api/schemas.py src/api/agent.py tests/providers/llm/test_factory.py tests/agent/test_service.py tests/api/test_agent.py`
  - `git commit -m "feat(agent,api): wire dynamic GitHub tools, bounds profile, and github_references"`

---

### Task 5: Full Quality Gate, Handover, Evidence & `be#11` Contract Sync

**Files:**
- Create: `docs/handovers/2026-12-19-ai-issue-9-backend.md`
- Create: `docs/evidence/2026-12-19-ai-issue-9/results.md`

- [ ] **Step 1: Run full offline quality gates**
  - `uv lock --check`
  - `uv run --locked ruff check .`
  - `uv run --locked ruff format --check <changed non-deleted .py files>`
  - `git diff --check`
  - `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"`
- [ ] **Step 2: Write handover (`be#11`) & evidence (`results.md`)**
  - Document exact `X-Internal-Service-Key` / `INTERNAL_SERVICE_KEY` header, 4 endpoint DTOs, HTTP error mappings (`401/403`, `404`, `413`, `429`, `5xx`), `LOCAL_SKIPPED`, and `limit=20` (`1..50`).
  - Record exact pass/skip/deselected counts and explicitly state live `be#11` / GitHub / Gemini cloud calls not executed offline.
- [ ] **Step 3: Commit docs & post contract sync comment on `NEXORA-UIT/be#11`**
  - `git add docs/handovers/2026-12-19-ai-issue-9-backend.md docs/evidence/2026-12-19-ai-issue-9/results.md`
  - `git commit -m "docs: add ai#9 Backend handover and verification evidence"`
  - `gh issue comment 11 --repo NEXORA-UIT/be --body-file <handover-summary>` (or ask user before pushing/PR!).
