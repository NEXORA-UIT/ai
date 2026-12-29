"""Board-scoped retrieval and grounded answer orchestration."""

from __future__ import annotations

import logging
import os
from time import perf_counter
from uuid import UUID, uuid4

from src.answering.answer import (
    AnswerProviderError,
    EvidenceScopeError,
    answer_with_sources,
)
from src.answering.schemas import AnswerResult, GroundedPrompt
from src.observability.langfuse_trace import TraceRecord, get_runtime_tracer
from src.persistence.board_index import BoardIndexError, board_kb_operation
from src.persistence.errors import DatabaseConnectionError
from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL
from src.providers.llm.adapters import SessionAnswerClient
from src.providers.llm.contracts import LlmConfigurationError
from src.providers.llm.factory import create_llm_session
from src.retrieval.schemas import RerankedChunk

logger = logging.getLogger("uvicorn.error").getChild("nexora.generation")


class AnswerRetrievalError(RuntimeError):
    """The answer use case could not retrieve evidence."""


class AnswerConfigurationError(RuntimeError):
    """Evidence is available but the answer provider is not configured."""


class AnswerGenerationError(RuntimeError):
    """The grounding pipeline failed outside of the provider call."""


class _LazyGeminiClient:
    def complete(self, prompt: GroundedPrompt) -> dict[str, object]:
        # answer_with_sources checks scope/context before invoking this boundary.
        with create_llm_session() as session:
            return SessionAnswerClient(session).complete(prompt)


def _retrieve_evidence(
    question: str, board_id: UUID, *, top_k: int, candidate_k: int
) -> list[RerankedChunk]:
    from src.retrieval.search_documents import retrieve_reranked_chunks

    return retrieve_reranked_chunks(
        question, board_id, top_k=top_k, candidate_k=candidate_k
    )


@board_kb_operation
def answer_question(
    question: str, board_id: UUID, *, top_k: int, candidate_k: int
) -> AnswerResult:
    request_started = perf_counter()
    started = request_started
    try:
        evidence = _retrieve_evidence(
            question, board_id, top_k=top_k, candidate_k=candidate_k
        )
    except (DatabaseConnectionError, BoardIndexError):
        raise
    except Exception as exc:
        raise AnswerRetrievalError("Answer retrieval failed") from exc

    retrieval_ms = (perf_counter() - started) * 1000
    logger.info(
        "RAG answer retrieval_ms=%.0f evidence_count=%d",
        retrieval_ms,
        len(evidence),
    )
    started = perf_counter()
    try:
        result = answer_with_sources(
            question, board_id, evidence, client=_LazyGeminiClient()
        )
    except AnswerProviderError as exc:
        if isinstance(exc.__cause__, LlmConfigurationError):
            raise AnswerConfigurationError("AI model is not configured") from None
        raise
    except EvidenceScopeError:
        raise
    except Exception as exc:
        raise AnswerGenerationError("Answer generation failed") from exc

    e2e_ms = (perf_counter() - request_started) * 1000
    logger.info(
        "RAG answer generation_ms=%.0f refused=%s",
        (perf_counter() - started) * 1000,
        result.refused,
    )
    try:
        tracer = get_runtime_tracer()
        try:
            tracer.record_trace(
                TraceRecord(
                    request_id=str(uuid4()),
                    board_id=str(board_id),
                    route_kind="rag",
                    model=(
                        os.environ.get(
                            "GEMINI_CHAT_MODEL", DEFAULT_GEMINI_CHAT_MODEL
                        ).strip()
                        or DEFAULT_GEMINI_CHAT_MODEL
                    ),
                    thinking_level="medium",
                    status="refused" if result.refused else "answered",
                    citation_count=len(result.citations),
                    retrieval_ms=retrieval_ms,
                    e2e_ms=e2e_ms,
                    question_preview=question,
                    answer_preview=result.text,
                )
            )
        finally:
            close_fn = getattr(tracer, "close", None)
            if callable(close_fn):
                close_fn()
    except Exception:
        pass
    return result
