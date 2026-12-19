# Verification Evidence — `NEXORA-UIT/ai#9`

- **Branch:** `feat/ws3-ai-github-tools` (base: `staging` at `51b3790`)
- **Date:** 2026-12-19

## 1. Offline Quality Gates (Executed & Observed)

| Check | Command | Result |
| --- | --- | --- |
| Lockfile integrity | `uv lock --check` | Passed (`Resolved 48 packages in 1ms`) |
| Linter | `uv run --locked ruff check .` | Passed (`All checks passed!`) |
| Formatter check | `uv run --locked ruff format --check` (15 changed/added `.py` files) | Passed (`15 files already formatted`) |
| Diff hygiene | `git diff --check` | Passed (exit `0`) |
| Offline test suite | `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"` | `900 passed, 1 skipped, 49 deselected` (`33.93s`) |

## 2. New Test Coverage Added for `ai#9`

- `tests/agent/test_http_github_provider.py` (`12` tests): `X-Internal-Service-Key` auth, `follow_redirects=False`, `LOCAL_SKIPPED` active repo filtering, query parameters for `tree`/`file`/`activity`, mapping `401/403 -> revoked`, `404 -> not_found`, `413 -> file_too_large`, `429 -> rate_limit`, timeout -> `timeout`, `5xx`/redirect/invalid JSON -> `unavailable`, cross-board `EvidenceScopeError`, and secret exclusion.
- `tests/agent/test_github_tools.py` (`27` tests): forbidden/traversal/mixed-case/Windows/control-char paths, binary NUL rejection, `12,000` char truncation, secret redaction (`ghp_`, `github_pat_`, `AIza`, `sk-`, `Bearer`, private keys), single vs multi-repo allowlist enforcement, `limit` validation (`1..50`, default `20`), out-of-allowlist activity filtering, and untrusted-data framing.
- `tests/agent/test_github_runner_integration.py` (`3` tests): GitHub-only `[G1]` citation mapping & deduplication, hallucinated `[G9]` / injected `[S1]` rejection, and `EvidenceScopeError` turn abort.
- Updates in `tests/providers/llm/test_factory.py`, `tests/agent/test_service.py`, `tests/api/test_agent.py`: `thinking_level`/`budget_seconds` forwarding, `github_enabled=False`/`None`/`True` gating, `401/403 -> HTTP 502` on explicit `github_enabled=True`, active GitHub bounds (`8/6/60.0s`, `max_context_chars=24_000`, `45.0s`, `thinking_level="low"`), safe tool error JSON payloads, and `github_references` JSON serialization.

## 3. Deselected / Live Scope Not Run Here

- `49` tests deselected by `-m "not integration and not cloud and not real_model and not database"`.
- Live integration against `NEXORA-UIT/be#11` (`/api/v1/internal/boards/{board_id}/github/*`), real GitHub connector tokens, and live Gemini cloud calls were not executed in this offline run (waiting for `be#11` implementation).
