"""Agent service orchestration layer for Board-scoped chat interactions."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from uuid import UUID, uuid4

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
from src.validation import BOARD_ID_INVALID_UUID, QUESTION_TEXT_REQUIRED

logger = logging.getLogger("uvicorn.error")


class AgentModelConfigurationError(RuntimeError):
    """Raised when Groq model credentials or configuration are absent."""


def chat_with_agent(
    question: str,
    board_id: str | UUID,
    *,
    top_k: int = 5,
    candidate_k: int | None = None,
    limits: Limits | None = None,
    model: Model | None = None,
    retriever: Retriever | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> RunResult:
    """Run one bounded Agent chat request against authorized Board documents.

    If model is not injected, it is loaded from environment via GroqResponsesModel.
    If retriever is not injected, HybridSearchRetriever is used.
    """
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

    if model is not None:
        return run(
            question=question.strip(),
            context=context,
            model=model,
            retriever=active_retriever,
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
            retriever=active_retriever,
            limits=effective_limits,
            clock=clock,
        )
