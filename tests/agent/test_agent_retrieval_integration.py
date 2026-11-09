"""Integration test connecting GroqResponsesModel, Runner, and Retriever."""

from __future__ import annotations

import json
from unittest.mock import patch
from uuid import UUID

import httpx

from src.agent.groq_model import GroqResponsesModel
from src.agent.retriever import HybridSearchRetriever
from src.agent.runner import RequestContext, run
from src.retrieval.schemas import SearchChunk, SearchResult

BOARD_ID = "11111111-1111-4111-8111-111111111111"
DOC_ID = "22222222-2222-4222-8222-222222222222"
CHUNK_ID = "33333333-3333-4333-8333-333333333333"


def test_agent_tool_calling_retrieval_e2e_flow():
    """Verify full loop: question -> model tool call -> retrieval -> grounded answer."""
    turn_counter = 0

    def mock_transport_handler(request: httpx.Request) -> httpx.Response:
        nonlocal turn_counter
        payload = json.loads(request.content)
        turn_counter += 1

        if turn_counter == 1:
            body = {
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call_abc123",
                        "name": "search_board_documents",
                        "arguments": json.dumps({"query": "leave policy"}),
                    }
                ],
            }
        else:
            inputs = payload.get("input", [])
            tool_outputs = [
                item for item in inputs if item.get("type") == "function_call_output"
            ]
            assert len(tool_outputs) == 1
            assert tool_outputs[0]["call_id"] == "call_abc123"
            assert "[S1]" in tool_outputs[0]["output"]

            answer_text = (
                "According to the leave policy, employees have 12 days off [S1]."
            )
            body = {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "output_text",
                                "text": answer_text,
                            }
                        ],
                    }
                ],
            }

        return httpx.Response(200, json=body)

    mock_transport = httpx.MockTransport(mock_transport_handler)
    model = GroqResponsesModel(
        model="openai/gpt-oss-20b",
        api_key="mock-key",
        transport=mock_transport,
    )

    fake_search_result = SearchResult(
        question="leave policy",
        board_id=BOARD_ID,
        chunks=(
            SearchChunk(
                chunk_id=CHUNK_ID,
                document_id=DOC_ID,
                chunk_index=0,
                file_name="leave_policy.docx",
                content="Employees are entitled to 12 days off annually.",
                page_number=1,
                start_offset=0,
                end_offset=46,
                rerank_score=0.98,
                rrf_score=0.033,
            ),
        ),
    )

    retriever = HybridSearchRetriever()

    with patch(
        "src.retrieval.search_documents.search_documents",
        return_value=fake_search_result,
    ) as mock_search:
        context = RequestContext(request_id="req-e2e-1", board_id=BOARD_ID)
        result = run(
            "What is the leave policy?",
            context=context,
            model=model,
            retriever=retriever,
        )

        mock_search.assert_called_once_with(
            question="leave policy",
            board_id=UUID(BOARD_ID),
            top_k=5,
        )

    assert result.status == "answered"
    assert result.reason_code == "answered"
    assert result.answer == (
        "According to the leave policy, employees have 12 days off [S1]."
    )
    assert len(result.citations) == 1
    citation = result.citations[0]
    assert citation.label == "[S1]"
    assert citation.document_id == DOC_ID
    assert citation.chunk_id == CHUNK_ID
    assert citation.page_number == 1
