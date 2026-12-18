"""Explicitly opted-in Google requests; all evidence/Board data is synthetic."""

import asyncio
import json
import os
import re
from importlib.metadata import version
from pathlib import Path
from time import monotonic
from uuid import UUID

import pytest
from google import genai

from src.agent import service as agent_service
from src.agent.models import BoardSummary, CardSearchResult, CardSummary
from src.answering import service as answer_service
from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL, GeminiLlmProvider
from src.providers.llm import factory
from src.retrieval.schemas import RerankedChunk, SourceChunk

pytestmark = pytest.mark.cloud
BOARD = "11111111-1111-4111-8111-111111111111"
CHUNK = "22222222-2222-4222-8222-222222222222"
CARD = "33333333-3333-4333-8333-333333333333"


@pytest.fixture
def live(monkeypatch, cloud_llm_opt_in, request):
    report = {
        "test": request.node.name,
        "status": "not_completed",
        "sdk": version("google-genai"),
        "requested_model": (
            os.environ.get("GEMINI_CHAT_MODEL", DEFAULT_GEMINI_CHAT_MODEL).strip()
            or DEFAULT_GEMINI_CHAT_MODEL
        ),
        "thinking_level": "MEDIUM",
        "llm_budget_seconds": 30,
        "data": "synthetic fixtures; no live Backend/DB",
        "attempts": [],
    }
    started = monotonic()

    def client_factory(**kwargs):
        client = genai.Client(**kwargs)
        original = client.aio.models.generate_content

        async def generate(**params):
            begin = monotonic()
            attempt = {"requested_model": params["model"]}
            try:
                response = await original(**params)
                returned = response.model_version or "unreported"
                attempt["returned_model"] = (
                    returned
                    if re.fullmatch(r"[A-Za-z0-9._:/-]{1,160}", returned)
                    else "unreported"
                )
                attempt["finish_reasons"] = [
                    str(c.finish_reason) for c in response.candidates or []
                ]
                return response
            except asyncio.CancelledError:
                attempt["error_type"] = "CancelledError"
                raise
            except Exception as exc:
                attempt["error_type"] = type(exc).__name__
                if isinstance(getattr(exc, "code", None), int):
                    attempt["http_status"] = exc.code
                raise
            finally:
                attempt["elapsed_seconds"] = round(monotonic() - begin, 3)
                report["attempts"].append(attempt)

        client.aio.models.generate_content = generate
        return client

    monkeypatch.setattr(
        factory,
        "GeminiLlmProvider",
        lambda **kwargs: GeminiLlmProvider(**kwargs, client_factory=client_factory),
    )
    try:
        yield report
    finally:
        report["elapsed_seconds"] = round(monotonic() - started, 3)
        directory = os.environ.get("NEXORA_LLM_SMOKE_REPORT_DIR")
        if directory:
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            (target / f"{request.node.name}.json").write_text(
                json.dumps(report, indent=2) + "\n", encoding="utf-8"
            )


def test_live_rag_verified_synthetic_sources(monkeypatch, live):
    chunk = RerankedChunk(
        source=SourceChunk(
            board_id=BOARD,
            document_id="44444444-4444-4444-8444-444444444444",
            chunk_id=CHUNK,
            chunk_index=0,
            file_name="synthetic-smoke.md",
            storage_key="fixture://synthetic",
            content="Tài liệu mẫu Nexora: mã phát hành là NEXORA-SMOKE-7429.",
            page_number=1,
            start_offset=0,
            end_offset=62,
        ),
        rerank_score=1.0,
        rrf_score=1.0,
    )
    monkeypatch.setattr(answer_service, "_retrieve_evidence", lambda *a, **kw: [chunk])
    try:
        result = answer_service.answer_question(
            "Theo tài liệu mẫu, mã phát hành Nexora là gì?",
            UUID(BOARD),
            top_k=1,
            candidate_k=1,
        )
    except Exception as exc:
        live.update(status="failed", error_type=type(exc).__name__)
        pytest.fail(f"RAG cloud smoke failed: {type(exc).__name__}", pytrace=False)
    valid = (
        not result.refused
        and "NEXORA-SMOKE-7429" in result.text
        and [c.chunk_id for c in result.citations] == [CHUNK]
    )
    live.update(
        status="passed" if valid else "failed",
        refused=result.refused,
        citation_count=len(result.citations),
    )
    if not valid:
        pytest.fail(
            "RAG smoke did not verify synthetic content and source", pytrace=False
        )


def test_live_agent_card_tool_and_verified_reference(live):
    class Retriever:
        def search(self, query, *, board_id, top_k):
            return []

    class BoardProvider:
        calls = []

        def get_board_summary(self, board_id):
            if board_id != BOARD:
                raise ValueError("fixture Board scope mismatch")
            self.calls.append("summary")
            return BoardSummary(BOARD, "Synthetic smoke", 1, 0, {"TODO": 1}, ())

        def search_board_cards(self, board_id, **kwargs):
            if board_id != BOARD:
                raise ValueError("fixture Board scope mismatch")
            self.calls.append("cards")
            return CardSearchResult(
                (CardSummary(CARD, "Sentinel demo", "HIGH", "TODO", "Tasks"),), 1, False
            )

    board = BoardProvider()
    result = agent_service.chat_with_agent(
        "Tìm thẻ Sentinel demo trên Board hiện tại và cho biết trạng thái, ưu tiên. "
        "Dẫn thẻ liên quan.",
        BOARD,
        retriever=Retriever(),
        board_provider=board,
    )
    valid = (
        result.status == "answered"
        and "sentinel demo" in (result.answer or "").lower()
        and any(c.card_id == CARD for c in result.referenced_cards)
        and "cards" in board.calls
    )
    live.update(
        status="passed" if valid else "failed",
        runner_status=result.status,
        reason_code=result.reason_code,
        board_tool_calls=board.calls,
        card_reference_count=len(result.referenced_cards),
    )
    if not valid:
        pytest.fail(
            f"Agent cloud smoke failed: status={result.status}; "
            f"reason={result.reason_code}",
            pytrace=False,
        )
