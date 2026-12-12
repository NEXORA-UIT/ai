import httpx

from src.agent.http_board_provider import HttpBoardDataProvider
from src.agent.runner import ModelReply, ToolCall
from src.agent.service import chat_with_agent
from src.agent.tools import EvidenceChunk

BOARD_ID = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"


class SequentialModel:
    def __init__(self, replies):
        self._replies = list(replies)

    def complete(self, messages, *, tools=None, tool=None):
        return self._replies.pop(0)


class FakeRetriever:
    def __init__(self, chunks):
        self._chunks = chunks

    def search(self, query: str, *, board_id: str, top_k: int):
        return self._chunks


def test_e2e_chat_with_http_board_provider_summary():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/summary"):
            assert request.headers.get("x-internal-service-key") == "secret-key"
            return httpx.Response(
                200,
                json={
                    "board_id": BOARD_ID,
                    "title": "Core Board",
                    "total_cards": 5,
                    "overdue_cards": 1,
                    "status_counts": {"TODO": 2, "IN_PROGRESS": 2, "DONE": 1},
                    "lists": [
                        {
                            "id": "l1",
                            "name": "To Do",
                            "status_group": "TODO",
                            "card_count": 2,
                        }
                    ],
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http_provider = HttpBoardDataProvider(
        base_url="http://mock-backend",
        service_key="secret-key",
        transport=transport,
    )

    model = SequentialModel(
        [
            ModelReply(
                tool_calls=(
                    ToolCall(
                        call_id="call_sum",
                        name="get_board_summary",
                        arguments="{}",
                    ),
                ),
            ),
            ModelReply(
                text="Board hiện tại có 5 công việc, trong đó 1 công việc đã quá hạn."
            ),
        ]
    )

    result = chat_with_agent(
        "Tóm tắt tiến độ bảng",
        board_id=BOARD_ID,
        model=model,
        board_provider=http_provider,
    )

    assert result.status == "answered"
    assert "5 công việc" in result.answer
    assert result.referenced_cards == ()


def test_e2e_chat_with_http_board_provider_card_search():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/cards/search"):
            assert request.headers.get("x-internal-service-key") == "secret-key"
            return httpx.Response(
                200,
                json={
                    "cards": [
                        {
                            "id": "c0000000-0000-0000-0000-000000000001",
                            "title": "Deploy API to AWS",
                            "priority": "HIGH",
                            "status_group": "IN_PROGRESS",
                            "list_name": "In Development",
                            "due_date": "2026-11-20T10:00:00Z",
                            "is_overdue": False,
                        }
                    ],
                    "total_count": 1,
                    "has_more": False,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http_provider = HttpBoardDataProvider(
        base_url="http://mock-backend",
        service_key="secret-key",
        transport=transport,
    )

    model = SequentialModel(
        [
            ModelReply(
                tool_calls=(
                    ToolCall(
                        call_id="call_search",
                        name="search_board_cards",
                        arguments='{"query": "AWS"}',
                    ),
                ),
            ),
            ModelReply(
                text="Tìm thấy task [C1] Deploy API to AWS đang được thực hiện."
            ),
        ]
    )

    result = chat_with_agent(
        "Tìm task AWS",
        board_id=BOARD_ID,
        model=model,
        board_provider=http_provider,
    )

    assert result.status == "answered"
    assert len(result.referenced_cards) == 1
    ref = result.referenced_cards[0]
    assert ref.label == "[C1]"
    assert ref.card_id == "c0000000-0000-0000-0000-000000000001"
    assert ref.title == "Deploy API to AWS"


def test_e2e_chat_with_http_board_provider_combined_doc_and_card():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/cards/search"):
            return httpx.Response(
                200,
                json={
                    "cards": [
                        {
                            "id": "c0000000-0000-0000-0000-000000000002",
                            "title": "Setup OAuth2 login",
                            "priority": "MEDIUM",
                            "status_group": "TODO",
                            "list_name": "Backlog",
                            "due_date": None,
                            "is_overdue": False,
                        }
                    ],
                    "total_count": 1,
                    "has_more": False,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    http_provider = HttpBoardDataProvider(
        base_url="http://mock-backend",
        service_key="secret-key",
        transport=transport,
    )

    doc_chunk = EvidenceChunk(
        board_id=BOARD_ID,
        document_id="doc-security",
        chunk_id="chk-sec-1",
        content="Nexora utilizes Google OAuth2 and JWT for user authentication.",
        page_number=2,
    )
    retriever = FakeRetriever([doc_chunk])

    model = SequentialModel(
        [
            ModelReply(
                tool_calls=(
                    ToolCall(
                        call_id="call_doc",
                        name="search_board_documents",
                        arguments='{"query": "OAuth2"}',
                    ),
                ),
            ),
            ModelReply(
                tool_calls=(
                    ToolCall(
                        call_id="call_card",
                        name="search_board_cards",
                        arguments='{"query": "OAuth2"}',
                    ),
                ),
            ),
            ModelReply(
                text=(
                    "Hệ thống xác thực qua OAuth2 [S1]. Hiện tại có công việc "
                    "[C1] Setup OAuth2 login đang ở Backlog."
                )
            ),
        ]
    )

    result = chat_with_agent(
        "Tài liệu và task liên quan đến OAuth2",
        board_id=BOARD_ID,
        model=model,
        retriever=retriever,
        board_provider=http_provider,
    )

    assert result.status == "answered"
    assert len(result.citations) == 1
    assert result.citations[0].label == "[S1]"
    assert result.citations[0].document_id == "doc-security"

    assert len(result.referenced_cards) == 1
    assert result.referenced_cards[0].label == "[C1]"
    assert result.referenced_cards[0].card_id == "c0000000-0000-0000-0000-000000000002"
