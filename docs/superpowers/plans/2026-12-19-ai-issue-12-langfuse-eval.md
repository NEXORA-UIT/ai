# Langfuse Runtime Tracing & 25-Question RAG Eval (`NEXORA-UIT/ai#12`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add fail-open Langfuse v4 OTLP runtime tracing (`embedding_ms`, `retrieval_ms`, `llm_ttft_ms`, `e2e_ms`) to `/v1/answer`, `/v1/agent/chat`, and `/v1/agent/chat/stream`, create a reproducible 25-question Nexora SRS Golden Dataset, implement deterministic scorecard metrics (`Precision@3`, `Recall@3`, `Hit Rate@3`, `Faithfulness`, `Refusal`, `Answer Relevance`, `p95` latencies), and run a live A/B (`LOW` vs `MEDIUM`) Gemini benchmark exporting JSON, Markdown, and UTF-8 BOM CSV artifacts.

**Architecture:** Place runtime tracing in `src/observability/langfuse_trace.py` using `httpx` OTLP/HTTP JSON with zero new dependencies. Wire it fail-open into `src/answering/service.py` and `src/agent/service.py`. Keep `evaluation/golden/synthetic/` untouched and add `evaluation/golden/nexora_srs/` (`20` answerable + `5` negative). Extend `evaluation/metrics.py` with `context_precision_at_k`, add `evaluation/scorecard.py` for metrics + CSV/JSON/Markdown rendering, and build `evaluation/run_benchmark.py` to cache `gemini-embedding-001` vectors and run identical retrieval across `LOW` and `MEDIUM` `gemini-3.5-flash-lite` streams.

**Tech Stack:** Python 3.12, `httpx`, `google-genai` 2.34.0 (`gemini-embedding-001` + `gemini-3.5-flash-lite`), `rank-bm25`, stdlib `csv`/`json`/`hashlib`, `pytest`, `ruff`, `uv`.

**Spec:** `docs/superpowers/specs/2026-12-19-ai-issue-12-langfuse-eval-design.md`

## Global Constraints

- Zero new dependencies in `pyproject.toml` (reuse `httpx`, `rank-bm25`, `google-genai`, stdlib `csv`).
- Langfuse runtime tracing is fail-open, disabled when keys missing, and privacy-first (`LANGFUSE_CAPTURE_TEXT=0` default; redact secrets when `=1`).
- Keep `evaluation/golden/synthetic/` and its SHA-256 manifest completely untouched.
- Golden Dataset `evaluation/golden/nexora_srs/` has exactly `25` Vietnamese questions (`20` answerable + `5` negative/unanswerable) with verified SHA-256 checksums in `manifest.json`.
- Always separate acceptance targets from real measured results (report actual numbers even if below target; explicitly mark in-memory retrieval vs pgvector).
- Export `scorecard.json`, `report.md`, `cases_low.csv`, and `cases_medium.csv` (`utf-8-sig` / UTF-8 BOM for Excel) into `docs/evidence/2026-12-19-ai-issue-12/`.
- Product code/messages in English; specs/plans/handovers/reports/PR comments in Vietnamese.

## Review Focus

- **Langfuse network failure or missing keys:** Must never raise or alter `/v1/answer`, `/v1/agent/chat`, or SSE responses, and must never log auth secrets.
- **`LANGFUSE_CAPTURE_TEXT=0` vs `=1`:** Raw question/answer strings never appear in OTLP payload when `=0`; secrets matching `ghp_`/`AIza`/`Bearer` are redacted when `=1`.
- **Golden Dataset checksum tampering or unbalanced counts:** `manifest.json` SHA-256 check fails loudly on edit; test enforces `20` answerable + `5` negative with valid UUID `board_id` and non-empty `expected_facts`.
- **Division-by-zero or empty datasets in scorecard metrics:** `context_precision_at_k`, `negative_refusal_rate`, `answer_relevance`, and `latency_summary` handle missing negative/answerable buckets safely returning `None` instead of crashing.
- **Google free-tier `HTTP 429` during 50-query A/B benchmark:** Runner supports `--delay-seconds` pacing and retries `429`/`503` cleanly with bounded backoff (recording retry count and never fabricating a passing answer if still failing).

---

### Task 1: `src/observability/langfuse_trace.py` & Runtime Wiring

**Files:**
- Create: `src/observability/__init__.py`
- Create: `src/observability/langfuse_trace.py`
- Modify: `src/answering/service.py`
- Modify: `src/agent/service.py`
- Modify: `.env.example` (add `LANGFUSE_CAPTURE_TEXT=0`)
- Test: `tests/observability/test_langfuse_trace.py`

**Interfaces:**
- Produces:
  - `TraceRecord` frozen dataclass (`request_id`, `board_id`, `route_kind`, `model`, `thinking_level`, `status`, `citation_count`, `embedding_ms`, `retrieval_ms`, `llm_ttft_ms`, `e2e_ms`, `question_preview`, `answer_preview`)
  - `RuntimeLangfuseTracer(public_key=None, secret_key=None, base_url=None, capture_text=None, transport=None, timeout_seconds=3.0)` with `record_trace(record: TraceRecord) -> str | None`
  - `get_runtime_tracer() -> RuntimeLangfuseTracer`

- [ ] **Step 1: Write failing tests** in `tests/observability/test_langfuse_trace.py` covering disabled-without-keys, OTLP endpoint + Basic auth + v4 header + timing attributes, `LANGFUSE_CAPTURE_TEXT=0` omitting raw text vs `=1` redacting secrets, fail-open network timeout/500, and runtime wiring in `answer_question` + `stream_chat_with_agent`.
- [ ] **Step 2: Run tests to verify failure** — `uv run --locked pytest tests/observability/test_langfuse_trace.py -v`.
- [ ] **Step 3: Implement `src/observability/langfuse_trace.py`**, wire into `src/answering/service.py` and `src/agent/service.py`, and add `LANGFUSE_CAPTURE_TEXT=0` to `.env.example`.
- [ ] **Step 4: Run tests and ruff** — verify pass.
- [ ] **Step 5: Commit** — `feat(observability): add fail-open Langfuse runtime tracing for RAG and Agent`.

---

### Task 2: Reproducible 25-Question Golden Dataset (`evaluation/golden/nexora_srs/`)

**Files:**
- Create: `evaluation/golden/nexora_srs/corpus.jsonl`
- Create: `evaluation/golden/nexora_srs/queries.jsonl`
- Create: `evaluation/golden/nexora_srs/manifest.json`

**Interfaces:**
- Consumes: `evaluation/schemas.py` (`load_golden_cases`), `evaluation/manifest.py` (`load_evaluation_dataset`)
- Produces: Frozen versioned corpus + 25 Vietnamese questions (`20` answerable + `5` negative) with exact SHA-256 checksums.

- [ ] **Step 1: Author `corpus.jsonl`** with clean, non-PII Nexora SRS/architecture chunks spanning multi-domain PM, Kanban, Dependencies, Quick Notes, Specialty/Workload, RBAC, Knowledge Base RAG, GitHub Connector, HITL 7-action Proposals, AI Kill-Switch, and Native WebSocket.
- [ ] **Step 2: Author `queries.jsonl`** with exactly `25` grounded Vietnamese questions (`20` answerable referencing exact `chunk_id`s & `expected_facts` + `5` negative/unanswerable cases).
- [ ] **Step 3: Compute SHA-256 checksums and write `manifest.json`** (`kind="real_document_quality"`, `version="nexora-srs-v1"`, `embedding.model_id="gemini-embedding-001"`).
- [ ] **Step 4: Validate with `load_evaluation_dataset` and `load_golden_cases`**.
- [ ] **Step 5: Commit** — `feat(eval): add 25-question Nexora SRS golden dataset with checksums`.

---

### Task 3: Deterministic Scorecard Metrics & Exporters

**Files:**
- Modify: `evaluation/metrics.py` (add `context_precision_at_k`)
- Create: `evaluation/scorecard.py`
- Test: `tests/evaluation/test_nexora_srs_scorecard.py`

**Interfaces:**
- Consumes: `evaluation/schemas.py`, `evaluation/metrics.py`, `evaluation/latency.py`, `evaluation/answer_metrics.py`
- Produces:
  - `context_precision_at_k(cases, results, k) -> float | None`
  - `CaseEvalOutcome` dataclass (per-case retrieval, answer, citations, timings, status, retries)
  - `TARGETS: dict[str, float]` matching `ai#12` acceptance thresholds
  - `negative_refusal_rate(outcomes) -> float | None`
  - `answer_relevance_score(case, answer_text, refused) -> float`
  - `ground_truth_faithfulness_score(case, retrieved_ids, citation_ids, refused) -> float`
  - `compute_scorecard(cases, outcomes, *, metadata) -> dict[str, object]`
  - `write_scorecard_artifacts(output_dir, scorecard_ab, outcomes_by_mode)` writing `scorecard.json`, `report.md`, `cases_low.csv`, `cases_medium.csv` (`utf-8-sig`)

- [ ] **Step 1: Write failing tests** in `tests/evaluation/test_nexora_srs_scorecard.py` verifying `nexora_srs` manifest integrity + `20`/`5` counts, `context_precision_at_k` exact AP@3 math, `negative_refusal_rate`, `answer_relevance_score`, `ground_truth_faithfulness_score`, empty-bucket `None` handling, and UTF-8 BOM CSV/JSON/Markdown output.
- [ ] **Step 2: Run tests to verify failure** — `uv run --locked pytest tests/evaluation/test_nexora_srs_scorecard.py -v`.
- [ ] **Step 3: Implement `context_precision_at_k` and `evaluation/scorecard.py`**.
- [ ] **Step 4: Run `tests/evaluation/` and `ruff`** — verify all existing synthetic tests stay green too.
- [ ] **Step 5: Commit** — `feat(eval): add deterministic Precision@3, relevance, refusal, and CSV scorecard`.

---

### Task 4: Live A/B Benchmark Runner & Real Gemini Execution

**Files:**
- Create: `evaluation/run_benchmark.py`
- Create: `docs/evidence/2026-12-19-ai-issue-12/scorecard.json`
- Create: `docs/evidence/2026-12-19-ai-issue-12/report.md`
- Create: `docs/evidence/2026-12-19-ai-issue-12/cases_low.csv`
- Create: `docs/evidence/2026-12-19-ai-issue-12/cases_medium.csv`

- [ ] **Step 1: Implement `evaluation/run_benchmark.py`** loading `evaluation/golden/nexora_srs/manifest.json`, embedding corpus & 25 queries once with `gemini-embedding-001` (1024-dim, cached per run), running in-memory hybrid BM25 + dense cosine + RRF top-3 retrieval, then streaming live `gemini-3.5-flash-lite` (`--thinking low` and `--thinking medium`, `--delay-seconds` RPM pacing, bounded `429`/`503` retry tracking) and writing all 4 artifacts.
- [ ] **Step 2: Run live A/B benchmark** against real Gemini API (`--modes low,medium --delay-seconds 4.5 --output-dir docs/evidence/2026-12-19-ai-issue-12`) and verify real measured outputs (transparently recording any failed/below-target cases).
- [ ] **Step 3: Run full offline quality gates** — `uv lock --check`, `uv run --locked ruff check .`, `git diff --check`, `uv run --locked pytest -q -m "not integration and not cloud and not real_model and not database"`.
- [ ] **Step 4: Commit** — `feat(eval): add A/B benchmark runner and record 25-question Gemini evaluation evidence`.
