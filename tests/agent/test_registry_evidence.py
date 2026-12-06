"""Request-wide evidence regressions through the default service and HTTP wire."""

import json
from dataclasses import replace

import httpx
import pytest

from src.agent.groq_model import GroqResponsesModel
from src.agent.http_board_provider import HttpBoardDataProvider
from src.agent.models import BoardSummary, CardSearchResult, CardSummary
from src.agent.runner import Limits
from src.agent.service import chat_with_agent
from src.agent.tools import EvidenceChunk

BOARD = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
OTHER_BOARD = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
FIRST = EvidenceChunk(BOARD, "doc-first", "chunk-first", "first evidence")
SECOND = EvidenceChunk(BOARD, "doc-second", "chunk-second", "second evidence")
FIRST_CARD = CardSummary("card-first", "First card", "HIGH", "TODO", "Todo")
SECOND_CARD = CardSummary("card-second", "Second card", "LOW", "DONE", "Done")


class Retriever:
    def __init__(self, **results):
        self.results = results

    def search(self, query, *, board_id, top_k):
        assert board_id == BOARD
        return self.results[query]


class Provider:
    def __init__(self, **cards):
        self.cards = cards
        self.summary = BoardSummary(BOARD, "Authorized Board", 2, 0, {}, ())
        self.summary_calls = []

    def get_board_summary(self, board_id):
        self.summary_calls.append(board_id)
        return self.summary

    def search_board_cards(self, board_id, *, query, **kwargs):
        assert board_id == BOARD
        cards = self.cards[query]
        return CardSearchResult(cards, len(cards), False)


def chat(retriever, provider, calls, answer, *, limits=None):
    """Keep the real service/registry/runner/adapter; replace only remote I/O."""
    requests = []

    def respond(request):
        requests.append(json.loads(request.content))
        index = len(requests) - 1
        if index < len(calls):
            name, arguments = calls[index]
            output = [
                {
                    "type": "function_call",
                    "call_id": f"call-{index}",
                    "name": name,
                    "arguments": json.dumps(arguments),
                }
            ]
        else:
            output = [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": answer}],
                }
            ]
        return httpx.Response(200, json={"status": "completed", "output": output})

    with GroqResponsesModel(
        model="offline", api_key="synthetic-key", transport=httpx.MockTransport(respond)
    ) as model:
        result = chat_with_agent(
            "Compare evidence",
            BOARD,
            model=model,
            retriever=retriever,
            board_provider=provider,
            limits=limits,
        )
    return result, requests


def outputs(request):
    return [
        item["output"]
        for item in request["input"]
        if item.get("type") == "function_call_output"
    ]


@pytest.mark.parametrize("duplicates", [False, True])
def test_two_document_searches_keep_request_labels_and_citation_ids(duplicates):
    retriever = Retriever(
        first=(FIRST, FIRST) if duplicates else (FIRST,),
        second=(FIRST, SECOND, SECOND) if duplicates else (SECOND,),
    )
    result, requests = chat(
        retriever,
        Provider(),
        [("search_board_documents", {"query": query}) for query in ("first", "second")],
        "Second [S2] compared with first [S1]",
        limits=Limits(max_chunks=2, max_context_chars=29),
    )
    first, second = [json.loads(value)["chunks"] for value in outputs(requests[-1])]
    assert [(c["label"], c["document_id"]) for c in first] == [("[S1]", "doc-first")]
    assert [(c["label"], c["document_id"]) for c in second] == [("[S2]", "doc-second")]
    assert result.status == "answered"
    assert [(c.label, c.document_id, c.chunk_id) for c in result.citations] == [
        ("[S2]", "doc-second", "chunk-second"),
        ("[S1]", "doc-first", "chunk-first"),
    ]


@pytest.mark.parametrize("duplicates", [False, True])
def test_two_card_searches_keep_request_labels_and_card_ids(duplicates):
    provider = Provider(
        first=(FIRST_CARD, FIRST_CARD) if duplicates else (FIRST_CARD,),
        second=(FIRST_CARD, SECOND_CARD, SECOND_CARD) if duplicates else (SECOND_CARD,),
    )
    result, requests = chat(
        Retriever(),
        provider,
        [("search_board_cards", {"query": query}) for query in ("first", "second")],
        "Second [C2] compared with first [C1]",
    )
    first, second = outputs(requests[-1])
    assert "[C1] First card" in first
    assert first.count("First card") == 1
    assert "[C2] Second card" in second
    assert second.count("Second card") == 1
    assert "[C3]" not in second
    if duplicates:
        assert "[C1] First card" in second
    assert result.status == "answered"
    assert [(c.label, c.card_id) for c in result.referenced_cards] == [
        ("[C2]", "card-second"),
        ("[C1]", "card-first"),
    ]


def test_registry_skips_oversized_first_chunk_before_serializing_model_request():
    huge = replace(FIRST, content="X" * 20000)
    result, requests = chat(
        Retriever(first=(huge, SECOND)),
        Provider(),
        [("search_board_documents", {"query": "first"})],
        "Fits [S1]",
        limits=Limits(max_context_chars=12000),
    )
    chunks = json.loads(outputs(requests[-1])[0])["chunks"]
    assert [(c["label"], c["chunk_id"], c["content"]) for c in chunks] == [
        ("[S1]", "chunk-second", "second evidence"),
    ]
    assert "X" * 100 not in json.dumps(requests[-1])
    assert result.status == "answered"
    assert [c.document_id for c in result.citations] == ["doc-second"]


@pytest.mark.parametrize("budget", ["chunks", "characters"])
def test_registry_budget_covers_cumulative_serialized_search_outputs(budget):
    limits = (
        Limits(max_chunks=1) if budget == "chunks" else Limits(max_context_chars=20)
    )
    result, requests = chat(
        Retriever(first=(FIRST,), second=(SECOND,)),
        Provider(),
        [("search_board_documents", {"query": query}) for query in ("first", "second")],
        "Available evidence [S1]",
        limits=limits,
    )
    first, second = [json.loads(value)["chunks"] for value in outputs(requests[-1])]
    assert [c["chunk_id"] for c in first] == ["chunk-first"]
    assert second == []
    assert "second evidence" not in json.dumps(requests[-1])
    assert result.status == "answered"
    assert [c.document_id for c in result.citations] == ["doc-first"]


def test_registry_stops_without_model_followup_when_no_chunk_fits_budget():
    result, requests = chat(
        Retriever(first=(replace(FIRST, content="X" * 20000),)),
        Provider(),
        [("search_board_documents", {"query": "first"})],
        "INSUFFICIENT_EVIDENCE",
    )
    assert (result.status, result.reason_code) == (
        "insufficient_evidence",
        "context_budget",
    )
    assert len(requests) == 1
    assert result.citations == ()


@pytest.mark.parametrize(
    "board_id,expected_status",
    [(OTHER_BOARD, "evidence_scope_error"), ("malformed", "retrieval_error")],
)
def test_registry_document_scope_error_returns_result_before_model_followup(
    board_id, expected_status
):
    result, requests = chat(
        Retriever(first=(replace(FIRST, board_id=board_id, content="Foreign secret"),)),
        Provider(),
        [("search_board_documents", {"query": "first"})],
        "Unsafe answer",
    )
    assert (result.status, result.reason_code) == (expected_status, expected_status)
    assert len(requests) == 1
    assert "Foreign secret" not in json.dumps(requests)
    assert result.answer is None


@pytest.mark.parametrize("http_provider", [False, True])
def test_service_rejects_foreign_summary_before_any_model_followup(http_provider):
    provider = Provider()
    provider.summary = replace(
        provider.summary, board_id=OTHER_BOARD, title="Foreign secret"
    )
    if http_provider:
        provider = HttpBoardDataProvider(
            "http://offline-backend",
            "synthetic-key",
            transport=httpx.MockTransport(
                lambda request: httpx.Response(
                    200,
                    json={"board_id": OTHER_BOARD, "title": "Foreign secret"},
                )
            ),
        )
    try:
        result, requests = chat(
            Retriever(),
            provider,
            [("get_board_summary", {})],
            "Unsafe answer",
        )
    finally:
        if http_provider:
            provider.close()
    assert (result.status, result.reason_code) == (
        "evidence_scope_error",
        "evidence_scope_error",
    )
    assert len(requests) == 1
    assert "Foreign secret" not in json.dumps(requests)
    assert result.answer is None


def test_summary_handler_validates_extra_arguments_before_calling_provider():
    provider = Provider()
    result, requests = chat(
        Retriever(),
        provider,
        [("get_board_summary", {"board_id": OTHER_BOARD})],
        "Unexpected answer",
        limits=Limits(max_corrections=0),
    )
    assert result.status == "invalid_arguments"
    assert provider.summary_calls == []
    assert len(requests) == 1
