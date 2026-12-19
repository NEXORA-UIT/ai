"""Tests for Nexora SRS 25-question dataset, scorecard metrics, and exporters."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.manifest import load_evaluation_dataset
from evaluation.metrics import context_precision_at_k
from evaluation.schemas import GoldenCase, RetrievalFailure
from evaluation.scorecard import (
    CaseEvalOutcome,
    answer_relevance_score,
    compute_scorecard,
    ground_truth_faithfulness_score,
    negative_refusal_rate,
    write_scorecard_artifacts,
)

BOARD = "99999999-9999-4999-8999-999999999999"


def test_nexora_srs_dataset_integrity_and_counts() -> None:
    ds = load_evaluation_dataset(Path("evaluation/golden/nexora_srs"))
    assert ds.version == "nexora-srs-v1"
    assert len(ds.cases) == 25
    assert sum(c.answerable for c in ds.cases) == 20
    assert sum(not c.answerable for c in ds.cases) == 5
    for case in ds.cases:
        if case.answerable:
            assert case.expected_facts
            assert case.expected_chunk_ids


def test_context_precision_at_k_exact_ap() -> None:
    c1 = GoldenCase("q1", BOARD, ("a", "b"), True, ("f",), ("a",))
    c2 = GoldenCase("q2", BOARD, ("x",), True, ("f",), ("x",))
    c_neg = GoldenCase("q3", BOARD, (), False, (), ())
    # c1: ["a", "z", "b"] -> rank 1 hit (1/1), rank 3 hit (2/3) -> AP@3 = (1 + 2/3) / 2
    # c2: failure -> 0.0
    score = context_precision_at_k(
        [c1, c2, c_neg],
        [["a", "z", "b"], RetrievalFailure("err"), ["z"]],
        k=3,
    )
    expected = (((1.0 + 2.0 / 3.0) / 2.0) + 0.0) / 2.0
    assert score == pytest.approx(expected)
    assert context_precision_at_k([c_neg], [[]], k=3) is None


def test_relevance_faithfulness_refusal_and_artifacts(tmp_path: Path) -> None:
    ans_case = GoldenCase(
        "What is default?",
        BOARD,
        ("c1",),
        True,
        ("gemini-3.5-flash-lite", "1024"),
        ("c1",),
    )
    neg_case = GoldenCase("Salary?", BOARD, (), False, (), ())

    assert answer_relevance_score(
        ans_case, "Model mặc định là gemini-3.5-flash-lite với 1024 chiều.", False
    ) == pytest.approx(1.0)
    assert answer_relevance_score(ans_case, "Chỉ nhắc 1024.", False) == pytest.approx(
        0.5
    )
    assert answer_relevance_score(ans_case, "", True) == 0.0
    assert answer_relevance_score(neg_case, "", True) == 1.0
    assert answer_relevance_score(neg_case, "100 triệu", False) == 0.0

    assert ground_truth_faithfulness_score(ans_case, ("c1",), ("c1",), False) == 1.0
    assert ground_truth_faithfulness_score(ans_case, ("c1",), ("c9",), False) == 0.0
    assert ground_truth_faithfulness_score(neg_case, ("c1",), (), True) == 1.0
    assert ground_truth_faithfulness_score(neg_case, ("c1",), ("c1",), False) == 0.0

    outcomes = [
        CaseEvalOutcome(
            case_index=1,
            question=ans_case.question,
            answerable=True,
            expected_chunk_ids=("c1",),
            retrieved_chunk_ids=("c1", "c2", "c3"),
            emitted_citation_ids=("c1",),
            refused=False,
            answer_text="Model là gemini-3.5-flash-lite và 1024.",
            status="answered",
            embedding_ms=10.0,
            retrieval_ms=50.0,
            llm_ttft_ms=500.0,
            e2e_ms=1200.0,
        ),
        CaseEvalOutcome(
            case_index=2,
            question=neg_case.question,
            answerable=False,
            expected_chunk_ids=(),
            retrieved_chunk_ids=("c1",),
            emitted_citation_ids=(),
            refused=True,
            answer_text="",
            status="refused",
            embedding_ms=8.0,
            retrieval_ms=40.0,
            llm_ttft_ms=400.0,
            e2e_ms=800.0,
        ),
    ]
    assert negative_refusal_rate(outcomes) == 1.0

    sc = compute_scorecard(
        [ans_case, neg_case],
        outcomes,
        metadata={"model": "gemini-3.5-flash-lite", "thinking_level": "low"},
    )
    assert sc["metrics"]["context_precision_at_3"]["measured"] == 1.0
    assert sc["metrics"]["negative_refusal_rate"]["status"] == "PASS"
    assert sc["metrics"]["p95_retrieval_ms"]["measured"] == pytest.approx(49.5)

    write_scorecard_artifacts(
        tmp_path,
        {"dataset_version": "nexora-srs-v1", "low": sc, "medium": sc},
        {"low": outcomes, "medium": outcomes},
    )
    csv_bytes = (tmp_path / "cases_low.csv").read_bytes()
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel
    assert (
        json.loads((tmp_path / "scorecard.json").read_text(encoding="utf-8"))[
            "dataset_version"
        ]
        == "nexora-srs-v1"
    )
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "LOW" in report and "MEDIUM" in report
    assert "in-memory" in report.lower()
