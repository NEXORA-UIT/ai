"""Internal API endpoint for Board-scoped Agentic chat with tool calling."""

from __future__ import annotations

import asyncio
import json
import logging
import threading

import anyio
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse

from src.agent.runner import Message
from src.agent.service import (
    AgentModelConfigurationError,
    chat_with_agent,
    stream_chat_with_agent,
)
from src.agent.tools import EvidenceScopeError
from src.api.config import (
    AGENT_CHAT_ROUTE_PATH,
    AGENT_CHAT_STREAM_ROUTE_PATH,
    API_V1_PREFIX,
    DATABASE_UNAVAILABLE_DETAIL,
)
from src.api.maintenance import raise_index_http_error
from src.api.schemas import (
    AgentBoardReference,
    AgentCardReference,
    AgentChatRequest,
    AgentChatResponse,
    AgentCitation,
    AgentGitHubReference,
    AgentProposedAction,
    AgentUsageMetrics,
)
from src.api.security import require_service_key
from src.persistence.board_index import BoardIndexError, board_kb_session
from src.persistence.errors import DatabaseConnectionError
from src.providers.llm.adapters import AI_UNAVAILABLE_MESSAGE
from src.providers.llm.factory import (
    LlmRuntimeConfig,
    UnsupportedByokProviderError,
)

router = APIRouter(prefix=API_V1_PREFIX, tags=["Agent"])


class _CancellableStreamingResponse(StreamingResponse):
    """StreamingResponse that cancels the worker and closes the iterator on exit."""

    def __init__(
        self,
        content,
        *,
        cancel_event: threading.Event,
        **kwargs,
    ) -> None:
        super().__init__(content, **kwargs)
        self._cancel_event = cancel_event

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._cancel_event.set()
            aclose = getattr(self.body_iterator, "aclose", None)
            if callable(aclose):
                with anyio.CancelScope(shield=True):
                    try:
                        await aclose()
                    except Exception:
                        pass
logger = logging.getLogger("uvicorn.error")


def _raise_agent_http_error(exc: Exception) -> None:
    if isinstance(exc, BoardIndexError):
        raise_index_http_error(exc)
    if isinstance(exc, DatabaseConnectionError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=DATABASE_UNAVAILABLE_DETAIL,
        ) from exc
    if isinstance(exc, AgentModelConfigurationError):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AI model is not configured",
        ) from exc
    if isinstance(exc, PermissionError):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="GitHub integration authentication failed",
        ) from exc
    if isinstance(exc, EvidenceScopeError):
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Upstream evidence scope validation failed",
        ) from exc
    if isinstance(exc, UnsupportedByokProviderError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    if isinstance(exc, ValueError):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    logger.exception("Agent chat execution failed")
    raise HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Agent execution failed",
    ) from exc


def _to_runtime_llm_config(request: AgentChatRequest) -> LlmRuntimeConfig | None:
    if request.llm_config is None:
        return None
    fallback_key = (
        request.llm_config.fallback_api_key.get_secret_value()
        if request.llm_config.fallback_api_key is not None
        else None
    )
    return LlmRuntimeConfig(
        provider=request.llm_config.provider,
        api_key=request.llm_config.api_key.get_secret_value(),
        model_name=request.llm_config.model_name,
        fallback_provider=request.llm_config.fallback_provider,
        fallback_model_name=request.llm_config.fallback_model_name,
        fallback_api_key=fallback_key,
    )


def _to_runner_history(request: AgentChatRequest) -> tuple[Message, ...]:
    return tuple(Message(item.role, item.content) for item in request.history)


def _format_sse(event: str, payload: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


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
                history=_to_runner_history(request),
                user_role=request.user_role,
                domain_category=request.domain_category,
                llm_config=_to_runtime_llm_config(request),
            )
    except Exception as exc:
        _raise_agent_http_error(exc)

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
        board_references=[
            AgentBoardReference(
                label=ref.label,
                key=ref.key,
                board_id=ref.board_id,
                title=ref.title,
            )
            for ref in result.board_references
        ],
        proposed_actions=[
            AgentProposedAction(**action.to_dict())
            for action in result.proposed_actions
        ],
        usage=(
            AgentUsageMetrics(
                prompt_tokens=result.usage.prompt_tokens,
                completion_tokens=result.usage.completion_tokens,
                total_tokens=result.usage.total_tokens,
                thoughts_tokens=result.usage.thoughts_tokens,
                is_estimated=result.usage.is_estimated,
            )
            if result.usage is not None
            else None
        ),
        provider=result.provider,
        model=result.model,
    )


@router.post(
    AGENT_CHAT_STREAM_ROUTE_PATH,
    summary="Stream AI Agent chat response via Server-Sent Events",
    description=(
        "Execute a multi-turn Board-scoped Agent turn and emit SSE events "
        "(start, tool, delta, done with is_persisted=false, or error). "
        "Pre-flight errors return HTTP JSON statuses before streaming starts."
    ),
    responses={
        200: {"content": {"text/event-stream": {}}},
        401: {"description": "Missing or invalid service key"},
        422: {"description": "Invalid question, history, Board ID, or limits"},
        500: {"description": "Agent execution failed"},
        502: {"description": "Upstream authentication or evidence scope error"},
        503: {"description": "AI database or model configuration is unavailable"},
    },
    dependencies=[Depends(require_service_key)],
)
async def agent_board_chat_stream(
    request: AgentChatRequest, http_request: Request
) -> StreamingResponse:
    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue[tuple[str, dict[str, object]] | None] = asyncio.Queue()
    ready_future: asyncio.Future[Exception | None] = loop.create_future()
    cancel_event = threading.Event()
    started = False
    history_messages = _to_runner_history(request)
    runtime_llm_config = _to_runtime_llm_config(request)

    def _resolve_ready(exc: Exception | None) -> None:
        if not ready_future.done():
            ready_future.set_result(exc)

    def _safe_resolve_ready(exc: Exception | None) -> None:
        try:
            loop.call_soon_threadsafe(_resolve_ready, exc)
        except RuntimeError:
            pass

    def _safe_put(item: tuple[str, dict[str, object]] | None) -> None:
        try:
            loop.call_soon_threadsafe(event_queue.put_nowait, item)
        except RuntimeError:
            pass

    def _on_event(name: str, payload: dict[str, object]) -> None:
        nonlocal started
        if name == "start" and not started:
            started = True
            _safe_resolve_ready(None)
        _safe_put((name, payload))

    def _worker() -> None:
        try:
            with board_kb_session(request.board_id):
                stream_chat_with_agent(
                    question=request.question,
                    board_id=request.board_id,
                    top_k=request.top_k,
                    github_enabled=request.github_enabled,
                    history=history_messages,
                    user_role=request.user_role,
                    domain_category=request.domain_category,
                    llm_config=runtime_llm_config,
                    on_event=_on_event,
                    cancel_event=cancel_event,
                )
        except Exception as exc:
            if not started:
                _safe_resolve_ready(exc)
            else:
                logger.exception("Agent stream execution failed")
                _safe_put(
                    (
                        "error",
                        {
                            "request_id": "",
                            "status": "model_error",
                            "reason_code": "model_error",
                            "detail": "Agent execution failed.",
                        },
                    )
                )
        finally:
            if not started:
                _safe_resolve_ready(
                    RuntimeError("Agent stream exited before starting")
                )
            _safe_put(None)

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    try:
        startup_error = await ready_future
    except BaseException:
        cancel_event.set()
        raise
    if startup_error is not None:
        cancel_event.set()
        _raise_agent_http_error(startup_error)

    def _parse_asgi_spec_version() -> tuple[int, ...]:
        raw = http_request.scope.get("asgi", {}).get("spec_version", "2.0")
        try:
            return tuple(int(part) for part in str(raw).split("."))
        except ValueError:
            return (2, 0)

    # On ASGI < 2.4 (e.g. 2.3), Starlette's StreamingResponse.__call__ already
    # runs listen_for_disconnect(receive). Only own receive here on ASGI >= 2.4
    # so there is always a single reader task per response lifecycle.
    own_receive = _parse_asgi_spec_version() >= (2, 4)

    async def _wait_for_disconnect() -> None:
        try:
            empty_body_replays = 0
            backoff_seconds = 0.1
            while True:
                message = await http_request.receive()
                msg_type = message.get("type")
                if msg_type == "http.disconnect":
                    return
                if msg_type == "http.request" and not message.get("more_body", False):
                    # Standard ASGI blocks on the next receive() until http.disconnect
                    # with zero polling. Only back off if a wrapper replays empty
                    # http.request frames without blocking.
                    empty_body_replays += 1
                    if empty_body_replays >= 2:
                        await asyncio.sleep(backoff_seconds)
                        backoff_seconds = min(backoff_seconds * 2, 1.0)
        except asyncio.CancelledError:
            return
        except Exception:
            return

    async def _event_generator():
        disconnect_task: asyncio.Task[None] | None = (
            asyncio.create_task(_wait_for_disconnect()) if own_receive else None
        )
        queue_task: asyncio.Task[tuple[str, dict[str, object]] | None] | None = None
        try:
            while True:
                if disconnect_task is None:
                    item = await event_queue.get()
                else:
                    queue_task = asyncio.create_task(event_queue.get())
                    done, _ = await asyncio.wait(
                        {queue_task, disconnect_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if disconnect_task in done:
                        cancel_event.set()
                        break
                    item = queue_task.result()
                    queue_task = None
                if item is None:
                    break
                event_name, payload = item
                yield _format_sse(event_name, payload)
        finally:
            cancel_event.set()
            pending: list[asyncio.Task[object]] = []
            if queue_task is not None and not queue_task.done():
                queue_task.cancel()
                pending.append(queue_task)
            if disconnect_task is not None and not disconnect_task.done():
                disconnect_task.cancel()
                pending.append(disconnect_task)
            if pending:
                with anyio.CancelScope(shield=True):
                    await asyncio.gather(*pending, return_exceptions=True)

    return _CancellableStreamingResponse(
        _event_generator(),
        cancel_event=cancel_event,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
