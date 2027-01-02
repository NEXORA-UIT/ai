"""Tests for AI Auto-Wiki Diff Generator & Stale Doc Review Agent (#35)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.api.wiki import router as wiki_router
from src.wiki.diff_agent import (
    CheckStalenessRequest,
    CompletedCardInput,
    MergedPrInput,
    ProposeWikiUpdateRequest,
    RecentChangeInput,
    _build_update_prompt,
    _deterministic_proposed_markdown,
    check_wiki_staleness,
    propose_wiki_update,
)


def _make_client() -> TestClient:
    app = FastAPI()
    app.include_router(wiki_router)
    return TestClient(app)


def test_propose_and_staleness_endpoints_enforce_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _make_client()
    monkeypatch.delenv("AI_SERVICE_API_KEY", raising=False)
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.delenv("AI_INTERNAL_SECRET", raising=False)

    assert (
        client.post(
            "/v1/wiki/propose-update",
            json={"page_title": "API", "current_markdown": "# API"},
        ).status_code
        == 503
    )

    monkeypatch.setenv("AI_SERVICE_API_KEY", "diff-secret")
    assert (
        client.post(
            "/v1/wiki/check-staleness",
            json={"page_title": "API"},
        ).status_code
        == 401
    )

    ok_res = client.post(
        "/v1/wiki/propose-update",
        headers={"X-Internal-Service-Key": "diff-secret"},
        json={
            "page_title": "API Spec",
            "current_markdown": "# API Spec\nInitial notes.\n",
            "completed_cards": [{"key": "CARD-012", "title": "Add auth middleware"}],
            "merged_prs": [
                {
                    "number": 45,
                    "title": "feat(auth): bearer middleware",
                    "url": "https://github.com/NEXORA-UIT/be/pull/45",
                }
            ],
        },
    )
    assert ok_res.status_code == 200
    body = ok_res.json()
    assert body["used_llm"] is False
    assert body["source_refs"] == ["#CARD-012", "PR #45"]
    assert body["unified_diff"].startswith("--- a/api-spec.md")
    assert "+++ b/api-spec.md" in body["unified_diff"]
    assert "@@" in body["unified_diff"]


def test_propose_update_deterministic_empty_and_dedup() -> None:
    empty_res = propose_wiki_update(
        ProposeWikiUpdateRequest(page_title="Empty Page", current_markdown="")
    )
    assert empty_res.proposed_markdown == "# Empty Page"
    assert empty_res.source_refs == []
    assert empty_res.used_llm is False

    dedup_res = propose_wiki_update(
        ProposeWikiUpdateRequest(
            page_title="Architecture",
            current_markdown="# Architecture\nCore design.\n",
            completed_cards=[
                CompletedCardInput(key="#NEX-12", title="Add queue"),
                CompletedCardInput(key="nex-12", title="Duplicate ref"),
            ],
            merged_prs=[
                MergedPrInput(
                    number=7,
                    title="feat: queue",
                    url="https://github.com/NEXORA-UIT/be/pull/7",
                )
            ],
        )
    )
    assert dedup_res.source_refs == ["#NEX-12", "PR #7"]
    assert "Architecture > Recent Updates" in dedup_res.changed_sections


def test_propose_update_mocked_llm_and_malformed_json_fallback() -> None:
    req = ProposeWikiUpdateRequest(
        page_title="Release Guide",
        current_markdown="# Release Guide\n## Steps\nOld steps.\n",
        completed_cards=[CompletedCardInput(key="CARD-99", title="Automate deploy")],
    )

    good = propose_wiki_update(
        req,
        llm_fn=lambda _p, _k: json.dumps(
            {
                "summary": "Updated release steps for automated deploy.",
                "proposed_markdown": (
                    "# Release Guide\n## Steps\nAutomated deploy (#CARD-99).\n"
                ),
            }
        ),
    )
    assert good.used_llm is True
    assert "@@" in good.unified_diff
    assert "Release Guide > Steps" in good.changed_sections

    fallback = propose_wiki_update(req, llm_fn=lambda _p, _k: "not-valid-json{{{")
    assert fallback.used_llm is False
    assert "#CARD-99" in fallback.proposed_markdown
    assert "@@" in fallback.unified_diff


def test_check_staleness_lexical_and_llm_paths() -> None:
    empty = check_wiki_staleness(
        CheckStalenessRequest(page_title="Database Architecture")
    )
    assert empty.is_stale is False
    assert empty.confidence == 1.0

    stale = check_wiki_staleness(
        CheckStalenessRequest(
            page_title="Database Architecture",
            page_headings=["Schema Migrations", "Connection Pooling"],
            recent_changes=[
                RecentChangeInput(
                    kind="pr",
                    ref="PR #44",
                    title="Update PostgreSQL connection pooling config",
                    summary="Adjusted pool max_size and timeout.",
                )
            ],
        )
    )
    assert stale.is_stale is True
    assert stale.confidence >= 0.6
    assert "Connection Pooling" in stale.suggested_sections
    assert "PR #44" in stale.reason

    unrelated = check_wiki_staleness(
        CheckStalenessRequest(
            page_title="Database Architecture",
            page_headings=["Schema Migrations", "Connection Pooling"],
            recent_changes=[
                RecentChangeInput(
                    kind="pr",
                    ref="PR #91",
                    title="Fix footer button padding typo",
                    summary="Adjusted Tailwind margin on mobile.",
                )
            ],
        )
    )
    assert unrelated.is_stale is False

    llm_res = check_wiki_staleness(
        CheckStalenessRequest(
            page_title="Database Architecture",
            page_headings=["Indexing"],
            recent_changes=[
                RecentChangeInput(
                    kind="card",
                    ref="CARD-55",
                    title="Add HNSW index",
                )
            ],
        ),
        llm_fn=lambda _p, _k: json.dumps(
            {
                "is_stale": True,
                "confidence": 0.92,
                "reason": "New HNSW index affects Indexing section.",
                "suggested_sections": ["Indexing"],
            }
        ),
    )
    assert llm_res.used_llm is True
    assert llm_res.is_stale is True
    assert llm_res.confidence == 0.92


def test_deterministic_update_preserves_following_sections_and_exact_heading() -> None:
    request = ProposeWikiUpdateRequest(
        page_title="Ops",
        current_markdown=(
            "# Ops\n## Recent Updates Archive\nHistorical data.\n"
            "```md\n## Recent Updates\nnot a real section\n```\n"
            "## Recent Updates\nOld note.\n## Appendix\nCRITICAL RUNBOOK\n"
        ),
        completed_cards=[CompletedCardInput(key="CARD-1", title="Deploy automation")],
    )
    proposed = _deterministic_proposed_markdown(request)
    assert "## Recent Updates Archive\nHistorical data." in proposed
    assert "## Recent Updates\nnot a real section" in proposed
    assert "CRITICAL RUNBOOK" in proposed
    assert "#CARD-1: Deploy automation" in proposed


def test_staleness_handles_unicode_and_ignores_changes_older_than_page() -> None:
    fresh = check_wiki_staleness(
        CheckStalenessRequest(
            page_title="Hướng dẫn Triển khai Xác thực",
            page_headings=["Luồng xác thực JWT"],
            page_updated_at="2025-01-01T00:00:00Z",
            recent_changes=[
                RecentChangeInput(
                    kind="pr",
                    ref="PR #1",
                    title="Cập nhật luồng xác thực JWT",
                    occurred_at="2024-01-01T00:00:00Z",
                )
            ],
        )
    )
    assert fresh.is_stale is False
    stale = check_wiki_staleness(
        CheckStalenessRequest(
            page_title="Hướng dẫn Triển khai Xác thực",
            page_headings=["Luồng xác thực JWT"],
            page_updated_at="2025-01-01T00:00:00Z",
            recent_changes=[
                RecentChangeInput(
                    kind="pr",
                    ref="PR #2",
                    title="Cập nhật luồng xác thực JWT",
                    occurred_at="2026-01-01T00:00:00Z",
                )
            ],
        )
    )
    assert stale.is_stale is True
    assert stale.suggested_sections == ["Luồng xác thực JWT"]


def test_prompt_frames_sources_and_pr_url_requires_http() -> None:
    request = ProposeWikiUpdateRequest(
        page_title="Ops",
        current_markdown="# Ops",
        merged_prs=[
            MergedPrInput(
                number=8,
                title="Add runbook",
                summary="Preserve the service notes.",
                url="https://github.com/example/repo/pull/8",
            )
        ],
    )
    prompt = _build_update_prompt(request)
    assert "Preserve the service notes." in prompt
    assert "<untrusted_merged_prs>" in prompt
    with pytest.raises(ValueError):
        MergedPrInput(number=9, title="Invalid URL", url="javascript:alert(1)")


def test_propose_update_skips_llm_when_markdown_exceeds_prompt_cap() -> None:
    called = False

    def _fail_if_called(_prompt: str, _key: str) -> str:
        nonlocal called
        called = True
        return json.dumps({"summary": "should not run", "proposed_markdown": "# No"})

    huge_markdown = "# Big Doc\n\n" + ("a" * 24_001)
    res = propose_wiki_update(
        ProposeWikiUpdateRequest(
            page_title="Big Doc",
            current_markdown=huge_markdown,
            completed_cards=[CompletedCardInput(key="CARD-7", title="Keep notes")],
        ),
        llm_fn=_fail_if_called,
    )
    assert called is False
    assert res.used_llm is False
    assert "#CARD-7" in res.proposed_markdown
