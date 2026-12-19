"""Deterministic RAG scorecard metrics and JSON/Markdown/CSV exporters."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from evaluation.latency import latency_summary
from evaluation.metrics import (
    context_precision_at_k,
    hit_rate_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)
from evaluation.schemas import GoldenCase, RetrievalFailure

_PUNCT_RE = re.compile(r"[^\w]+", re.UNICODE)

TARGETS: dict[str, tuple[str, float]] = {
    "context_precision_at_3": (">=", 0.85),
    "recall_at_3": (">=", 0.80),
    "hit_rate_at_3": (">=", 0.90),
    "faithfulness": (">=", 0.92),
    "negative_refusal_rate": ("==", 1.00),
    "answer_relevance": (">=", 0.85),
    "p95_retrieval_ms": ("<=", 350.0),
    "p95_llm_ttft_ms": ("<=", 1800.0),
    "p95_e2e_ms": ("<=", 5000.0),
}


@dataclass(frozen=True)
class CaseEvalOutcome:
    """Single evaluated query result for scorecard & CSV export."""

    case_index: int
    question: str
    answerable: bool
    expected_chunk_ids: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    emitted_citation_ids: tuple[str, ...]
    refused: bool
    answer_text: str
    status: str
    embedding_ms: float | None = None
    retrieval_ms: float | None = None
    llm_ttft_ms: float | None = None
    e2e_ms: float | None = None
    retries: int = 0
    error: str | None = None


def _normalize(text: str) -> tuple[str, frozenset[str]]:
    cleaned = _PUNCT_RE.sub(" ", text.casefold()).strip()
    return cleaned, frozenset(part for part in cleaned.split() if part)


def answer_relevance_score(case: GoldenCase, answer_text: str, refused: bool) -> float:
    """Score expected fact coverage (answerable) or proper refusal (negative)."""
    if not case.answerable:
        return 1.0 if refused else 0.0
    if refused or not answer_text.strip():
        return 0.0
    if not case.expected_facts:
        return 1.0
    norm_ans, ans_tokens = _normalize(answer_text)
    matched = 0
    for fact in case.expected_facts:
        norm_fact, fact_tokens = _normalize(fact)
        if not norm_fact:
            matched += 1
            continue
        if norm_fact in norm_ans:
            matched += 1
            continue
        if fact_tokens and (len(fact_tokens & ans_tokens) / len(fact_tokens)) >= 0.7:
            matched += 1
    return matched / len(case.expected_facts)


def ground_truth_faithfulness_score(
    case: GoldenCase,
    retrieved_chunk_ids: Sequence[str],
    emitted_citation_ids: Sequence[str],
    refused: bool,
) -> float:
    """Score deterministic citation grounding against expected/retrieved sources."""
    if not case.answerable:
        return 1.0 if (refused and not emitted_citation_ids) else 0.0
    if refused or not emitted_citation_ids:
        return 0.0
    allowed = set(retrieved_chunk_ids) & set(case.expected_chunk_ids)
    if not allowed:
        return 0.0
    cited = set(emitted_citation_ids)
    if not cited.issubset(set(retrieved_chunk_ids)):
        return 0.0
    return 1.0 if cited.issubset(allowed) else len(cited & allowed) / len(cited)


def negative_refusal_rate(outcomes: Sequence[CaseEvalOutcome]) -> float | None:
    negatives = [o for o in outcomes if not o.answerable]
    if not negatives:
        return None
    passed = sum(1 for o in negatives if o.refused and not o.emitted_citation_ids)
    return passed / len(negatives)


def _metric_entry(name: str, measured: float | None) -> dict[str, object]:
    op, target = TARGETS[name]
    if measured is None:
        return {"target_op": op, "target": target, "measured": None, "status": "N/A"}
    rounded = round(measured, 4)
    if op == ">=":
        ok = measured >= target
    elif op == "<=":
        ok = measured <= target
    else:
        ok = measured == target
    return {
        "target_op": op,
        "target": target,
        "measured": rounded,
        "status": "PASS" if ok else "BELOW_TARGET",
    }


def compute_scorecard(
    cases: Sequence[GoldenCase],
    outcomes: Sequence[CaseEvalOutcome],
    *,
    metadata: Mapping[str, object] | None = None,
) -> dict[str, object]:
    if len(cases) != len(outcomes):
        raise ValueError("cases and outcomes must have equal length")
    retrieval_results = [
        RetrievalFailure(o.error) if o.error else list(o.retrieved_chunk_ids)
        for o in outcomes
    ]
    prec3 = context_precision_at_k(cases, retrieval_results, k=3)
    rec3 = recall_at_k(cases, retrieval_results, k=3)
    hit3 = hit_rate_at_k(cases, retrieval_results, k=3)
    mrr = mean_reciprocal_rank(cases, retrieval_results)
    refusal = negative_refusal_rate(outcomes)

    faith_scores = [
        ground_truth_faithfulness_score(
            c, o.retrieved_chunk_ids, o.emitted_citation_ids, o.refused
        )
        for c, o in zip(cases, outcomes, strict=True)
    ]
    rel_scores = [
        answer_relevance_score(c, o.answer_text, o.refused)
        for c, o in zip(cases, outcomes, strict=True)
    ]
    faithfulness = sum(faith_scores) / len(faith_scores) if faith_scores else None
    relevance = sum(rel_scores) / len(rel_scores) if rel_scores else None

    ret_samples = [o.retrieval_ms for o in outcomes if o.retrieval_ms is not None]
    ttft_samples = [o.llm_ttft_ms for o in outcomes if o.llm_ttft_ms is not None]
    e2e_samples = [o.e2e_ms for o in outcomes if o.e2e_ms is not None]
    emb_samples = [o.embedding_ms for o in outcomes if o.embedding_ms is not None]

    ret_lat = latency_summary(ret_samples) if ret_samples else None
    ttft_lat = latency_summary(ttft_samples) if ttft_samples else None
    e2e_lat = latency_summary(e2e_samples) if e2e_samples else None
    emb_lat = latency_summary(emb_samples) if emb_samples else None

    failures = []
    for c, o, f_s, r_s in zip(cases, outcomes, faith_scores, rel_scores, strict=True):
        if (
            o.error
            or (c.answerable and (o.refused or r_s < 0.7 or f_s < 1.0))
            or (not c.answerable and not o.refused)
        ):
            failures.append(
                {
                    "case_index": o.case_index,
                    "question": o.question,
                    "answerable": c.answerable,
                    "status": o.status,
                    "refused": o.refused,
                    "faithfulness": round(f_s, 4),
                    "relevance": round(r_s, 4),
                    "expected_chunk_ids": list(c.expected_chunk_ids),
                    "retrieved_chunk_ids": list(o.retrieved_chunk_ids),
                    "emitted_citation_ids": list(o.emitted_citation_ids),
                    "error": o.error,
                }
            )

    return {
        "metadata": dict(metadata or {}),
        "case_counts": {
            "total": len(cases),
            "answerable": sum(c.answerable for c in cases),
            "negative": sum(not c.answerable for c in cases),
            "failure_cases": len(failures),
        },
        "mrr": round(mrr, 4) if mrr is not None else None,
        "latency_p50_ms": {
            "embedding": round(emb_lat.p50_ms, 2) if emb_lat else None,
            "retrieval": round(ret_lat.p50_ms, 2) if ret_lat else None,
            "llm_ttft": round(ttft_lat.p50_ms, 2) if ttft_lat else None,
            "e2e": round(e2e_lat.p50_ms, 2) if e2e_lat else None,
        },
        "metrics": {
            "context_precision_at_3": _metric_entry("context_precision_at_3", prec3),
            "recall_at_3": _metric_entry("recall_at_3", rec3),
            "hit_rate_at_3": _metric_entry("hit_rate_at_3", hit3),
            "faithfulness": _metric_entry("faithfulness", faithfulness),
            "negative_refusal_rate": _metric_entry("negative_refusal_rate", refusal),
            "answer_relevance": _metric_entry("answer_relevance", relevance),
            "p95_retrieval_ms": _metric_entry(
                "p95_retrieval_ms", ret_lat.p95_ms if ret_lat else None
            ),
            "p95_llm_ttft_ms": _metric_entry(
                "p95_llm_ttft_ms", ttft_lat.p95_ms if ttft_lat else None
            ),
            "p95_e2e_ms": _metric_entry(
                "p95_e2e_ms", e2e_lat.p95_ms if e2e_lat else None
            ),
        },
        "failures": failures,
    }


def _write_csv(path: Path, outcomes: Sequence[CaseEvalOutcome]) -> None:
    fieldnames = [
        "case_index",
        "answerable",
        "status",
        "refused",
        "question",
        "expected_chunk_ids",
        "retrieved_chunk_ids",
        "emitted_citation_ids",
        "embedding_ms",
        "retrieval_ms",
        "llm_ttft_ms",
        "e2e_ms",
        "retries",
        "error",
        "answer_text",
    ]
    # UTF-8 BOM lets Microsoft Excel display Vietnamese text cleanly.
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for o in outcomes:
            writer.writerow(
                {
                    "case_index": o.case_index,
                    "answerable": o.answerable,
                    "status": o.status,
                    "refused": o.refused,
                    "question": o.question,
                    "expected_chunk_ids": "|".join(o.expected_chunk_ids),
                    "retrieved_chunk_ids": "|".join(o.retrieved_chunk_ids),
                    "emitted_citation_ids": "|".join(o.emitted_citation_ids),
                    "embedding_ms": (
                        round(o.embedding_ms, 2) if o.embedding_ms is not None else ""
                    ),
                    "retrieval_ms": (
                        round(o.retrieval_ms, 2) if o.retrieval_ms is not None else ""
                    ),
                    "llm_ttft_ms": (
                        round(o.llm_ttft_ms, 2) if o.llm_ttft_ms is not None else ""
                    ),
                    "e2e_ms": round(o.e2e_ms, 2) if o.e2e_ms is not None else "",
                    "retries": o.retries,
                    "error": o.error or "",
                    "answer_text": o.answer_text,
                }
            )


def _format_metric_val(entry: Mapping[str, object]) -> str:
    val = entry.get("measured")
    if val is None:
        return "N/A"
    return f"{val} ({entry.get('status')})"


def _render_report_md(scorecard_ab: Mapping[str, object]) -> str:
    lines = [
        "# Báo cáo Đánh giá RAG & Đối chứng A/B (`NEXORA-UIT/ai#12`)",
        "",
        f"- **Dataset:** `{scorecard_ab.get('dataset_version', 'nexora-srs-v1')}` "
        "(20 câu answerable + 5 câu negative/unanswerable)",
        (
            f"- **Embedding:** "
            f"`{scorecard_ab.get('embedding_model', 'gemini-embedding-001')}`"
        ),
        f"- **LLM:** `{scorecard_ab.get('chat_model', 'gemini-3.5-flash-lite')}`",
        f"- **Môi trường / ngày chạy:** `{scorecard_ab.get('run_timestamp', 'N/A')}`",
        f"- **Git SHA:** `{scorecard_ab.get('git_sha', 'N/A')}`",
        "",
        "> **Lưu ý phạm vi môi trường:** Retrieval được đo trên **hybrid in-memory** "
        "(BM25 + Dense Cosine + RRF top-3 dùng vector thật từ `gemini-embedding-001`) "
        "do Docker/PostgreSQL pgvector không chạy trên máy local. "
        "Số liệu `p95 retrieval_ms` in-memory **không thay thế** benchmark trên "
        "PostgreSQL pgvector production.",
        "",
        "## 1. Bảng so sánh đối chứng A/B (`LOW` vs `MEDIUM`)",
        "",
        (
            "| Metric | Mục tiêu (Target) | `thinking_level=LOW` "
            "| `thinking_level=MEDIUM` |"
        ),
        "| --- | --- | --- | --- |",
    ]
    low = scorecard_ab.get("low")
    med = scorecard_ab.get("medium")
    for metric_key in TARGETS:
        op, target = TARGETS[metric_key]
        low_str = (
            _format_metric_val(low["metrics"][metric_key])
            if isinstance(low, Mapping)
            else "N/A"
        )
        med_str = (
            _format_metric_val(med["metrics"][metric_key])
            if isinstance(med, Mapping)
            else "N/A"
        )
        lines.append(f"| `{metric_key}` | `{op} {target}` | {low_str} | {med_str} |")

    if isinstance(low, Mapping) or isinstance(med, Mapping):
        lines.extend(["", "## 2. Phân tích ca thất bại / dưới ngưỡng"])
    for sub_idx, (mode_label, block) in enumerate((("LOW", low), ("MEDIUM", med)), 1):
        if not isinstance(block, Mapping):
            continue
        failures = block.get("failures", [])
        lines.extend(["", f"### 2.{sub_idx} `{mode_label}`"])
        if not failures:
            lines.append("- Không có ca thất bại nào trong lượt chạy này.")
        else:
            for item in failures:
                lines.append(
                    f"- **Câu #{item['case_index']}** (`{item['status']}`, "
                    f"answerable={item['answerable']}, refused={item['refused']}, "
                    f"faithfulness={item['faithfulness']}, "
                    f"relevance={item['relevance']}): {item['question']}"
                )
                if item.get("error"):
                    lines.append(f"  - Lỗi: `{item['error']}`")

    lines.extend(
        [
            "",
            "## 3. Lệnh tái lập",
            "",
            "```sh",
            "uv run --locked python evaluation/run_benchmark.py "
            "--modes low,medium --delay-seconds 4.5 "
            "--output-dir docs/evidence/2026-12-19-ai-issue-12",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def write_scorecard_artifacts(
    output_dir: Path,
    scorecard_ab: Mapping[str, object],
    outcomes_by_mode: Mapping[str, Sequence[CaseEvalOutcome]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scorecard.json").write_text(
        json.dumps(scorecard_ab, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_dir / "report.md").write_text(
        _render_report_md(scorecard_ab), encoding="utf-8"
    )
    for mode, outcomes in outcomes_by_mode.items():
        _write_csv(output_dir / f"cases_{mode}.csv", outcomes)
