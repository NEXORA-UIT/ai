"""Unit tests for chat_with_agent service function."""

from __future__ import annotations

import pytest

from src.agent.runner import ModelReply, RunResult, ToolCall
from src.agent.service import AgentModelConfigurationError, chat_with_agent
from src.agent.tools import EvidenceChunk

BOARD_ID = "11111111-1111-4111-8111-111111111111"


class FakeModel:
    def __init__(self, replies: list[ModelReply]):
        self._replies = list(replies)

    def complete(self, messages, *, tool):
        return self._replies.pop(0)


class FakeRetriever:
    def __init__(self, chunks: list[EvidenceChunk]):
        self._chunks = chunks

    def search(self, query: str, *, board_id: str, top_k: int):
        return self._chunks


def test_chat_with_agent_rejects_empty_question():
    with pytest.raises(ValueError, match="question"):
        chat_with_agent("   ", BOARD_ID)


def test_chat_with_agent_rejects_invalid_board_id():
    with pytest.raises(ValueError, match="board_id"):
        chat_with_agent("Hello", "not-a-uuid")


def test_chat_with_agent_raises_configuration_error_when_env_missing(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)

    with pytest.raises(AgentModelConfigurationError):
        chat_with_agent("Hello", BOARD_ID)


def test_chat_with_agent_succeeds_with_injected_model_and_retriever():
    chunk = EvidenceChunk(
        board_id=BOARD_ID,
        document_id="doc-1",
        chunk_id="chunk-1",
        content="Nexora was released in 2026.",
        page_number=1,
    )
    retriever = FakeRetriever([chunk])
    model = FakeModel(
        [
            ModelReply(
                tool_calls=(
                    ToolCall(
                        call_id="call_1",
                        name="search_board_documents",
                        arguments='{"query": "release"}',
                    ),
                ),
                provider_items=(),
            ),
            ModelReply(
                text="Nexora was released in 2026 [S1].",
                provider_items=(),
            ),
        ]
    )

    result = chat_with_agent(
        "When was Nexora released?",
        BOARD_ID,
        model=model,
        retriever=retriever,
        top_k=3,
    )

    assert isinstance(result, RunResult)
    assert result.status == "answered"
    assert result.answer == "Nexora was released in 2026 [S1]."
    assert len(result.citations) == 1
    assert result.citations[0].label == "[S1]"
    assert result.citations[0].chunk_id == "chunk-1"
    assert result.citations[0].document_id == "doc-1"
    assert result.citations[0].page_number == 1


def test_service_initializes_http_board_provider_when_env_set(monkeypatch):
    monkeypatch.setenv("BACKEND_INTERNAL_URL", "http://backend-api:3000")
    monkeypatch.setenv("INTERNAL_SERVICE_KEY", "test-secret")
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from src.agent.http_board_provider import HttpBoardDataProvider
    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert isinstance(provider, HttpBoardDataProvider)
    assert provider._base_url == "http://backend-api:3000"
    assert provider._service_key == "test-secret"


def test_service_raises_value_error_when_backend_url_without_key(
    monkeypatch,
):
    monkeypatch.setenv("BACKEND_INTERNAL_URL", "http://backend-api:3000")
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from src.agent.service import _resolve_board_provider

    with pytest.raises(
        ValueError,
        match="INTERNAL_SERVICE_KEY is required when BACKEND_INTERNAL_URL is set",
    ):
        _resolve_board_provider()


def test_service_falls_back_to_postgres_provider_when_database_url_set(monkeypatch):
    monkeypatch.delenv("BACKEND_INTERNAL_URL", raising=False)
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost:5432/test")

    from src.agent.postgres_board_provider import PostgresBoardDataProvider
    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert isinstance(provider, PostgresBoardDataProvider)


def test_service_prefers_http_provider_over_database_url(monkeypatch):
    monkeypatch.setenv("BACKEND_INTERNAL_URL", "http://backend-api:3000")
    monkeypatch.setenv("INTERNAL_SERVICE_KEY", "test-secret")
    monkeypatch.setenv("DATABASE_URL", "postgresql://test:test@localhost:5432/test")

    from src.agent.http_board_provider import HttpBoardDataProvider
    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert isinstance(provider, HttpBoardDataProvider)


def test_service_returns_none_when_no_provider_env_set(monkeypatch):
    monkeypatch.delenv("BACKEND_INTERNAL_URL", raising=False)
    monkeypatch.delenv("INTERNAL_SERVICE_KEY", raising=False)
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from src.agent.service import _resolve_board_provider

    provider = _resolve_board_provider()
    assert provider is None


def test_chat_with_agent_closes_locally_resolved_board_provider(monkeypatch):
    closed = []

    class DummyClosableProvider:
        def get_board_summary(self, board_id: str):
            raise NotImplementedError

        def search_board_cards(self, board_id: str, **kwargs):
            raise NotImplementedError

        def close(self):
            closed.append(True)

    dummy = DummyClosableProvider()
    monkeypatch.setattr("src.agent.service._resolve_board_provider", lambda: dummy)

    chunk = EvidenceChunk(
        board_id=BOARD_ID,
        document_id="doc-1",
        chunk_id="chunk-1",
        content="Nexora release info.",
        page_number=1,
    )
    retriever = FakeRetriever([chunk])
    model = FakeModel([ModelReply(text="Answer without tools.")])

    chat_with_agent("Question", BOARD_ID, model=model, retriever=retriever)

    assert closed == [True]
