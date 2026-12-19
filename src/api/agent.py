"""Internal API endpoint for Board-scoped Agentic chat with tool calling."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status

from src.agent.service import AgentModelConfigurationError, chat_with_agent
from src.agent.tools import EvidenceScopeError
from src.api.config import (
    AGENT_CHAT_ROUTE_PATH,
    API_V1_PREFIX,
    DATABASE_UNAVAILABLE_DETAIL,
)
from src.api.maintenance import raise_index_http_error
from src.api.schemas import (
    AgentCardReference,
    AgentChatRequest,
    AgentChatResponse,
    AgentCitation,
    AgentGitHubReference,
)
from src.api.security import require_service_key
from src.persistence.board_index import BoardIndexError, board_kb_session
from src.persistence.errors import DatabaseConnectionError
from src.providers.llm.adapters import AI_UNAVAILABLE_MESSAGE

router = APIRouter(prefix=API_V1_PREFIX, tags=["Agent"])
logger = logging.getLogger("uvicorn.error")


@router.post(
    AGENT_CHAT_ROUTE_PATH,
    response_model=AgentChatResponse,
    summary="Chat with the AI Agent using Board documents and cards",
    description=(
        "Run an agentic tool-calling loop that searches Board documents, "
        "inspects board summaries and cards, reasons over evidence, "
        "and returns an answer citing verified sources and cards. "
        "The caller must already be authorized for the supplied Board."
    ),
    responses={
        401: {"description": "Missing or invalid service key"},
        422: {"description": "Invalid question, Board ID, or limits"},
        500: {"description": "Agent execution failed"},
        502: {"description": "GitHub integration authentication or scope error"},
        503: {"description": "AI database or model configuration is unavailable"},
    },
    dependencies=[Depends(require_service_key)],
)
def agent_board_chat(request: AgentChatRequest) -> AgentChatResponse:
    """Execute one bounded agent chat request and return grounded results."""
    try:
        with board_kb_session(request.board_id):
            result = chat_with_agent(
                question=request.question,
                board_id=request.board_id,
                top_k=request.top_k,
                github_enabled=request.github_enabled,
            )
    except BoardIndexError as exc:
        raise_index_http_error(exc)
    except DatabaseConnectionError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=DATABASE_UNAVAILABLE_DETAIL,
        ) from exc
    except AgentModelConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI model is not configured",
        ) from exc
    except PermissionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="GitHub integration authentication failed",
        ) from exc
    except EvidenceScopeError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream evidence scope validation failed",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        logger.exception("Agent chat execution failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Agent execution failed",
        ) from exc

    return AgentChatResponse(
        request_id=result.request_id,
        board_id=request.board_id,
        question=request.question,
        status=result.status,
        reason_code=result.reason_code,
        answer=(
            AI_UNAVAILABLE_MESSAGE
            if result.status in {"model_error", "model_timeout", "model_incomplete"}
            else result.answer
        ),
        citations=[
            AgentCitation(
                label=citation.label,
                document_id=citation.document_id,
                chunk_id=citation.chunk_id,
                page_number=citation.page_number,
                file_name=citation.file_name,
                snippet=citation.snippet,
            )
            for citation in result.citations
        ],
        referenced_cards=[
            AgentCardReference(
                label=ref.label,
                card_id=ref.card_id,
                title=ref.title,
            )
            for ref in result.referenced_cards
        ],
        github_references=[
            AgentGitHubReference(
                label=ref.label,
                repository=ref.repository,
                kind=ref.kind,
                identifier=ref.identifier,
                path=ref.path,
                url=ref.url,
                title=ref.title,
            )
            for ref in result.github_references
        ],
    )
