"""Default Gemini service paths with real session/runner/validators, fake I/O."""

import json
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from src.agent import service as agent_service
from src.agent.board_tools import SEARCH_CARDS_TOOL_NAME, SUMMARY_TOOL_NAME
from src.agent.models import BoardSummary, CardSearchResult, CardSummary
from src.agent.runner import ModelIncompleteError, ModelReply, ToolCall
from src.agent.tools import TOOL_NAME, EvidenceChunk
from src.answering import service as answer_service
from src.answering.answer import AnswerProviderError, EvidenceScopeError
from src.main import create_app
from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL
from src.providers.llm import factory
from src.providers.llm.contracts import (
    LlmHttpError,
    LlmProtocolError,
    LlmTransportError,
)
from src.retrieval.schemas import RerankedChunk, SourceChunk
from tests.providers.llm.conftest import FakeClock

BOARD = "11111111-1111-4111-8111-111111111111"
OTHER = "22222222-2222-4222-8222-222222222222"
KEY = "test-service-key"
UNAVAILABLE = "AI is temporarily unavailable. Please try again."


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for name in (
        "GEMINI_API_KEY",
        "GEMINI_CHAT_MODEL",
        "BACKEND_INTERNAL_URL",
        "DATABASE_URL",
        "INTERNAL_SERVICE_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "legacy-key-must-not-be-used")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "legacy-key-must-not-be-used")
    monkeypatch.setenv("AI_SERVICE_API_KEY", KEY)
    from src.agent.groq_model import GroqResponsesModel
    from src.providers.deepseek import client

    monkeypatch.setattr(
        GroqResponsesModel, "from_env", lambda: pytest.fail("legacy Groq selected")
    )
    monkeypatch.setattr(
        client,
        "DeepSeekAnswerClient",
        lambda *a, **kw: pytest.fail("legacy DeepSeek selected"),
    )


class ScriptedProvider:
    def __init__(self, *outcomes, clock=None, elapsed=0):
        self.outcomes = list(outcomes)
        self.calls = []
        self.clock, self.elapsed = clock, elapsed

    async def generate(self, request, *, timeout_seconds):
        self.calls.append((request, timeout_seconds))
        if self.clock:
            self.clock.advance(self.elapsed)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


def install(monkeypatch, *outcomes, clock=None, elapsed=0):
    provider = ScriptedProvider(*outcomes, clock=clock, elapsed=elapsed)
    selected = []

    def build(**kwargs):
        selected.append(kwargs)
        return provider

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-synthetic-key")
    monkeypatch.setattr(factory, "GeminiLlmProvider", build)
    return provider, selected


def doc_chunk(board=BOARD):
    return RerankedChunk(
        source=SourceChunk(
            board_id=board,
            document_id="doc-1",
            chunk_id="chunk-1",
            chunk_index=0,
            file_name="guide.md",
            storage_key="private://secret",
            content="Nexora stores project documents.",
            page_number=1,
            start_offset=0,
            end_offset=31,
        ),
        rerank_score=0.9,
        rrf_score=0.03,
    )


class Retriever:
    def __init__(self, *, foreign=False, clock=None):
        self.calls = []
        self.foreign, self.clock = foreign, clock

    def search(self, query, *, board_id, top_k):
        self.calls.append((query, board_id))
        if self.clock:
            self.clock.advance(2)
        return [
            EvidenceChunk(
                OTHER if self.foreign else board_id,
                f"doc-{board_id}",
                f"chunk-{board_id}",
                f"source for {board_id}",
            )
        ]


def search(call="doc-call"):
    return ModelReply(tool_calls=(ToolCall(call, TOOL_NAME, '{"query":"deadline"}'),))


def answer(monkeypatch):
    monkeypatch.setattr(
        answer_service, "_retrieve_evidence", lambda *a, **kw: [doc_chunk()]
    )
    return answer_service.answer_question(
        "Tài liệu ghi gì?", UUID(BOARD), top_k=5, candidate_k=20
    )


def test_default_rag_uses_gemini_json_and_verified_citations(monkeypatch):
    provider, selected = install(
        monkeypatch,
        ModelReply(
            json.dumps(
                {
                    "answer": "**Tóm tắt**\n- Lưu tài liệu dự án.",
                    "cited_chunk_ids": ["chunk-1"],
                }
            )
        ),
    )
    result = answer(monkeypatch)
    assert not result.refused and result.citations[0].chunk_id == "chunk-1"
    assert result.text.startswith("**Tóm tắt**")
    assert selected == [
        {
            "api_key": "gemini-synthetic-key",
            "model": DEFAULT_GEMINI_CHAT_MODEL,
            "thinking_level": "medium",
        }
    ]
    request = provider.calls[0][0]
    assert request.kind == "rag" and not request.tools
    assert "private://" not in repr(request.messages)
    assert "Markdown" in request.messages[0].content
    assert "language" in request.messages[0].content


@pytest.mark.parametrize("key", ["", "  "])
def test_rag_missing_gemini_key_is_configuration_even_with_legacy_keys(
    monkeypatch, key
):
    monkeypatch.setenv("GEMINI_API_KEY", key)
    with pytest.raises(answer_service.AnswerConfigurationError):
        answer(monkeypatch)


def test_rag_no_evidence_does_not_create_a_session(monkeypatch):
    monkeypatch.setattr(answer_service, "_retrieve_evidence", lambda *a, **kw: [])
    monkeypatch.setattr(
        factory, "GeminiLlmProvider", lambda **kw: pytest.fail("client created")
    )
    result = answer_service.answer_question(
        "Question?", UUID(BOARD), top_k=5, candidate_k=20
    )
    assert result.refused and not result.citations


def test_rag_foreign_evidence_rejected_before_cloud(monkeypatch):
    provider, _ = install(monkeypatch, ModelReply("must not be used"))
    monkeypatch.setattr(
        answer_service, "_retrieve_evidence", lambda *a, **kw: [doc_chunk(OTHER)]
    )
    with pytest.raises(EvidenceScopeError):
        answer_service.answer_question("q", UUID(BOARD), top_k=5, candidate_k=20)
    assert not provider.calls


@pytest.mark.parametrize("text", ["not JSON", '{"answer":"a","cited_chunk_ids":1}'])
def test_bad_rag_format_is_provider_error_without_another_attempt(monkeypatch, text):
    provider, _ = install(monkeypatch, ModelReply(text))
    with pytest.raises(AnswerProviderError):
        answer(monkeypatch)
    assert len(provider.calls) == 1


def test_unknown_rag_source_is_refused_by_existing_validator(monkeypatch):
    install(
        monkeypatch, ModelReply('{"answer":"Invented","cited_chunk_ids":["unknown"]}')
    )
    assert answer(monkeypatch).refused


def test_default_agent_preserves_docs_cards_history_and_budget(monkeypatch):
    clock = FakeClock()
    provider, selected = install(
        monkeypatch,
        search(),
        ModelReply(tool_calls=(ToolCall("card-call", SEARCH_CARDS_TOOL_NAME, "{}"),)),
        ModelReply("## Tiến độ\n- **Tài liệu** [S1]\n- **Thẻ** [C1]"),
        clock=clock,
        elapsed=8,
    )

    class BoardProvider:
        calls = []

        def search_board_cards(self, board_id, **kwargs):
            self.calls.append(board_id)
            clock.advance(2)
            return CardSearchResult(
                (CardSummary("card-1", "Demo", "HIGH", "TODO", "Tasks"),), 1, False
            )

    board = BoardProvider()
    retriever = Retriever(clock=clock)
    result = agent_service.chat_with_agent(
        "Tiến độ?", BOARD, retriever=retriever, board_provider=board, clock=clock
    )
    assert result.status == "answered" and "**Thẻ**" in result.answer
    assert result.citations[0].label == "[S1]"
    assert result.referenced_cards[0].label == "[C1]"
    assert len(selected) == 1 and len(retriever.calls) == 1 and board.calls == [BOARD]
    assert [t for _, t in provider.calls] == [30, 22, 14]
    history = provider.calls[2][0].messages
    assert [m.tool_call_id for m in history if m.role == "tool"] == [
        "doc-call",
        "card-call",
    ]
    assert "[S1]" in history[3].content and "[C1]" in history[5].content
    assert "Markdown" in history[0].content
    assert {t["name"] for t in provider.calls[0][0].tools} == {
        TOOL_NAME,
        SUMMARY_TOOL_NAME,
        SEARCH_CARDS_TOOL_NAME,
    }


def test_default_agent_keeps_board_summary_tool(monkeypatch):
    install(
        monkeypatch,
        ModelReply(tool_calls=(ToolCall("s", SUMMARY_TOOL_NAME, "{}"),)),
        ModelReply("**Board** có 1 thẻ TODO."),
    )

    class BoardProvider:
        def get_board_summary(self, board_id):
            return BoardSummary(board_id, "Demo", 1, 0, {"TODO": 1}, ())

    result = agent_service.chat_with_agent(
        "Tóm tắt", BOARD, retriever=Retriever(), board_provider=BoardProvider()
    )
    assert result.status == "answered" and not result.citations


@pytest.mark.parametrize(
    "error,status",
    [
        (LlmHttpError(429), "model_error"),
        (LlmHttpError(503), "model_error"),
        (LlmTransportError(), "model_error"),
        (LlmProtocolError(), "model_error"),
        (TimeoutError(), "model_timeout"),
        (ModelIncompleteError("incomplete"), "model_incomplete"),
    ],
)
def test_agent_error_after_tool_never_replays_tool_or_falls_back(
    monkeypatch, error, status
):
    provider, selected = install(monkeypatch, search(), error)
    retriever = Retriever()
    result = agent_service.chat_with_agent("q", BOARD, retriever=retriever)
    assert result.status == status and result.status != "insufficient_evidence"
    assert len(provider.calls) == 2 and len(retriever.calls) == len(selected) == 1


def test_agent_missing_gemini_key_is_configuration(monkeypatch):
    with pytest.raises(agent_service.AgentModelConfigurationError):
        agent_service.chat_with_agent("q", BOARD, retriever=Retriever())


@pytest.mark.parametrize(
    "text",
    [
        "Answer [S2]",
        "Answer [Fake](https://invalid.example)",
        "Answer [11111111-1111-4111-8111-111111111111]",
    ],
)
def test_markdown_cannot_bypass_existing_reference_validation(monkeypatch, text):
    install(monkeypatch, search(), ModelReply(text), ModelReply(text))
    result = agent_service.chat_with_agent("q", BOARD, retriever=Retriever())
    assert result.status == "invalid_citation" and not result.citations


def test_foreign_board_docs_still_rejected(monkeypatch):
    provider, _ = install(monkeypatch, search())
    result = agent_service.chat_with_agent(
        "q", BOARD, retriever=Retriever(foreign=True)
    )
    assert result.status == "evidence_scope_error" and len(provider.calls) == 1


def test_parallel_board_requests_have_independent_histories(monkeypatch):
    providers = []

    def build(**kwargs):
        provider = ScriptedProvider(search(), ModelReply("Source [S1]"))
        providers.append(provider)
        return provider

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(factory, "GeminiLlmProvider", build)

    def execute(board):
        return agent_service.chat_with_agent("q", board, retriever=Retriever())

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(execute, (BOARD, OTHER)))
    assert [r.citations[0].chunk_id for r in results] == [
        f"chunk-{BOARD}",
        f"chunk-{OTHER}",
    ]
    for provider in providers:
        history = " ".join(m.content for m in provider.calls[1][0].messages)
        assert (BOARD in history) != (OTHER in history)


def post(path, question="q"):
    with TestClient(create_app()) as client:
        return client.post(
            path,
            headers={"Authorization": f"Bearer {KEY}"},
            json={"question": question, "board_id": BOARD},
        )


@pytest.mark.parametrize(
    "error",
    [
        LlmHttpError(429),
        LlmHttpError(503),
        TimeoutError(),
        ModelIncompleteError("incomplete"),
        LlmProtocolError(),
        LlmTransportError(),
    ],
)
def test_rag_failure_is_502_controlled_unavailable(monkeypatch, caplog, error):
    provider, _ = install(monkeypatch, error)
    monkeypatch.setattr(
        answer_service, "_retrieve_evidence", lambda *a, **kw: [doc_chunk()]
    )
    response = post("/v1/answer")
    assert response.status_code == 502 and response.json() == {"detail": UNAVAILABLE}
    assert len(provider.calls) == 1
    assert "gemini-synthetic-key" not in response.text + caplog.text


@pytest.mark.parametrize(
    "error,status",
    [
        (LlmHttpError(429), "model_error"),
        (LlmHttpError(503), "model_error"),
        (TimeoutError(), "model_timeout"),
        (ModelIncompleteError("incomplete"), "model_incomplete"),
        (LlmProtocolError(), "model_error"),
        (LlmTransportError(), "model_error"),
    ],
)
def test_agent_failure_keeps_envelope_and_has_safe_error_text(
    monkeypatch, error, status
):
    provider, _ = install(monkeypatch, error)
    monkeypatch.setattr(
        agent_service, "HybridSearchRetriever", lambda **kw: Retriever()
    )
    response = post("/v1/agent/chat")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == status and body["answer"] == UNAVAILABLE
    assert body["citations"] == body["referenced_cards"] == []
    assert len(provider.calls) == 1


def test_rag_context_that_does_not_fit_refuses_without_key_or_client(monkeypatch):
    from dataclasses import replace

    chunk = doc_chunk()
    oversized = replace(chunk, source=replace(chunk.source, content="x" * 100000))
    monkeypatch.setattr(
        answer_service, "_retrieve_evidence", lambda *a, **kw: [oversized]
    )
    monkeypatch.setattr(
        factory, "GeminiLlmProvider", lambda **kw: pytest.fail("client created")
    )
    result = answer_service.answer_question("q", UUID(BOARD), top_k=5, candidate_k=20)
    assert result.refused and not result.citations
