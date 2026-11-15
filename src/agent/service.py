"""Agent service orchestration layer for Board-scoped chat interactions."""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from uuid import UUID, uuid4

from src.agent.board_provider import BoardDataProvider
from src.agent.board_tools import (
    SEARCH_CARDS_TOOL_NAME,
    SUMMARY_TOOL_NAME,
    format_board_summary,
    format_card_search_result,
    search_cards_tool_schema,
    summary_tool_schema,
    validate_search_cards_args,
)
from src.agent.groq_model import GroqResponsesModel
from src.agent.retriever import HybridSearchRetriever
from src.agent.runner import (
    Limits,
    Model,
    RequestContext,
    Retriever,
    RunResult,
    run,
)
from src.agent.tool_registry import ToolExecutionResult, ToolRegistry
from src.agent.tools import TOOL_NAME, tool_schema, validate_query
from src.validation import BOARD_ID_INVALID_UUID, QUESTION_TEXT_REQUIRED

logger = logging.getLogger("uvicorn.error")


class AgentModelConfigurationError(RuntimeError):
    """Raised when Groq model credentials or configuration are absent."""


def build_default_tool_registry(
    retriever: Retriever,
    board_provider: BoardDataProvider | None = None,
) -> ToolRegistry:
    registry = ToolRegistry()

    def _handle_doc_search(
        ctx: RequestContext, args: str, lim: Limits
    ) -> ToolExecutionResult:
        q = validate_query(args, max_query_chars=lim.max_query_chars)
        chunks = tuple(retriever.search(q, board_id=ctx.board_id, top_k=lim.max_chunks))
        return ToolExecutionResult(
            content=json.dumps(
                {
                    "chunks": [
                        {
                            "label": f"[S{i + 1}]",
                            "content": c.content,
                            "document_id": c.document_id,
                            "chunk_id": c.chunk_id,
                            "page_number": c.page_number,
                        }
                        for i, c in enumerate(chunks)
                    ]
                }
            ),
            evidence_chunks=chunks,
            is_empty_result=len(chunks) == 0,
        )

    registry.register(
        TOOL_NAME,
        lambda lim: tool_schema(lim.max_query_chars),
        _handle_doc_search,
    )

    if board_provider is not None:
        registry.register(
            SUMMARY_TOOL_NAME,
            lambda lim: summary_tool_schema(),
            lambda ctx, args, lim: ToolExecutionResult(
                content=format_board_summary(
                    board_provider.get_board_summary(ctx.board_id)
                )
            ),
        )

        def _handle_card_search(
            ctx: RequestContext, args: str, lim: Limits
        ) -> ToolExecutionResult:
            parsed = validate_search_cards_args(
                args, max_query_chars=lim.max_query_chars
            )
            search_res = board_provider.search_board_cards(
                ctx.board_id,
                query=parsed.get("query"),
                status_group=parsed.get("status_group"),
                priority=parsed.get("priority"),
                is_overdue=parsed.get("is_overdue"),
                limit=parsed.get("limit", 20),
            )
            fmt_text, cards = format_card_search_result(search_res)
            return ToolExecutionResult(
                content=fmt_text,
                evidence_cards=cards,
                is_empty_result=search_res.total_count == 0,
            )

        registry.register(
            SEARCH_CARDS_TOOL_NAME,
            lambda lim: search_cards_tool_schema(lim.max_query_chars),
            _handle_card_search,
        )

    return registry


def _resolve_board_provider() -> BoardDataProvider | None:
    """Resolve board data provider from environment based on priority.

    Priority:
    1. BACKEND_INTERNAL_URL (HTTP provider)
    2. DATABASE_URL (Direct PostgreSQL provider)
    3. None
    """
    backend_url = os.environ.get("BACKEND_INTERNAL_URL")
    if backend_url and backend_url.strip():
        service_key = os.environ.get("INTERNAL_SERVICE_KEY")
        if not service_key or not service_key.strip():
            raise ValueError(
                "INTERNAL_SERVICE_KEY is required when BACKEND_INTERNAL_URL is set"
            )
        from src.agent.http_board_provider import HttpBoardDataProvider

        return HttpBoardDataProvider(base_url=backend_url, service_key=service_key)

    db_url = os.environ.get("DATABASE_URL")
    if db_url and db_url.strip():
        try:
            from src.agent.postgres_board_provider import PostgresBoardDataProvider

            return PostgresBoardDataProvider(db_url)
        except Exception:
            logger.warning(
                "Could not initialize PostgresBoardDataProvider from DATABASE_URL"
            )
            return None

    return None


def chat_with_agent(
    question: str,
    board_id: str | UUID,
    *,
    top_k: int = 5,
    candidate_k: int | None = None,
    limits: Limits | None = None,
    model: Model | None = None,
    retriever: Retriever | None = None,
    board_provider: BoardDataProvider | None = None,
    tool_registry: ToolRegistry | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Run bounded Agent chat against authorized Board tools."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError(QUESTION_TEXT_REQUIRED)

    try:
        board_uuid = UUID(str(board_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError(BOARD_ID_INVALID_UUID) from exc

    request_id = str(uuid4())
    context = RequestContext(request_id=request_id, board_id=str(board_uuid))

    effective_limits = limits or Limits(max_chunks=top_k)

    active_retriever = retriever or HybridSearchRetriever(candidate_k=candidate_k)

    active_board_provider = board_provider
    should_close_provider = False
    if active_board_provider is None and tool_registry is None:
        active_board_provider = _resolve_board_provider()
        should_close_provider = active_board_provider is not None

    try:
        active_registry = tool_registry
        if active_registry is None and active_board_provider is not None:
            active_registry = build_default_tool_registry(
                retriever=active_retriever,
                board_provider=active_board_provider,
            )

        if model is not None:
            return run(
                question=question.strip(),
                context=context,
                model=model,
                retriever=active_retriever if active_registry is None else None,
                tool_registry=active_registry,
                limits=effective_limits,
                clock=clock,
            )

        try:
            active_model = GroqResponsesModel.from_env()
        except (ValueError, TypeError) as exc:
            raise AgentModelConfigurationError(
                f"Groq agent model is not configured: {exc}"
            ) from exc

        with active_model:
            return run(
                question=question.strip(),
                context=context,
                model=active_model,
                retriever=active_retriever if active_registry is None else None,
                tool_registry=active_registry,
                limits=effective_limits,
                clock=clock,
            )
    finally:
        if should_close_provider and hasattr(active_board_provider, "close"):
            active_board_provider.close()
