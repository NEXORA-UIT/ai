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
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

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
