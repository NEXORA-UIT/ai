"""Single-attempt GenerateContent adapter; only the runner executes tools."""

import asyncio
import json
import logging
import math
import os
import random
import re
import threading
import time
from collections.abc import Callable
from uuid import uuid4

import httpx
from google import genai
from google.genai import errors, types
from pydantic import ValidationError

from src.agent.runner import (
    Message,
    ModelIncompleteError,
    ModelReply,
    ToolCall,
    UsageMetrics,
)
from src.providers.gemini.diagnostics import GeminiAttemptDiagnostics
from src.providers.llm.contracts import (
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
)

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_CHAT_MODEL = "gemini-3.5-flash-lite"
_VALID_GEMINI_MODEL_RE = re.compile(r"^gemini-[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_ATTEMPT_TIMEOUT_SECONDS = 25.0
_MAX_RETRIES = 2
_RETRY_BACKOFF_SECONDS = (0.5, 1.5)
_MIN_RETRY_REMAINING_SECONDS = 2.0


def _is_retryable_status(status_code: int) -> bool:
    return status_code in (429, 503)


def _is_retryable_httpx_error(exc: httpx.HTTPError) -> bool:
    return isinstance(
        exc, (httpx.ConnectTimeout, httpx.ReadTimeout, httpx.RemoteProtocolError)
    )


def _retry_delay_seconds(attempt_index: int) -> float:
    base = _RETRY_BACKOFF_SECONDS[min(attempt_index, len(_RETRY_BACKOFF_SECONDS) - 1)]
    return base + random.uniform(0.0, 0.2)


def _is_signature_only_part(part: types.Part) -> bool:
    return (
        part.text is None
        and part.function_call is None
        and part.inline_data is None
        and part.file_data is None
        and part.executable_code is None
        and part.code_execution_result is None
        and part.thought_signature is not None
    )


def normalize_gemini_model(model: object) -> str:
    """Validate and normalize the configured Gemini chat model name."""
    if not isinstance(model, str):
        raise LlmConfigurationError("invalid_provider_config")
    normalized = model.strip()
    if not _VALID_GEMINI_MODEL_RE.fullmatch(normalized):
        raise LlmConfigurationError("invalid_provider_config")
    return normalized


def _history(messages: tuple[Message, ...]) -> tuple[list[types.Content], str]:
    contents = []
    instructions = []
    call_names: dict[str, str] = {}
    native_ids: dict[str, str | None] = {}
    for message in messages:
        if message.role == "system":
            instructions.append(message.content)
            continue
        if message.role == "assistant":
            for call in message.tool_calls:
                if call.call_id:
                    call_names[call.call_id] = call.name
            native = [
                item["content"]
                for item in message.provider_items
                if item.get("provider") == "gemini" and "content" in item
            ]
            if native:
                native_contents = [
                    types.Content.model_validate(item) for item in native
                ]
                native_calls = [
                    part.function_call
                    for item in native_contents
                    for part in item.parts or []
                    if part.function_call is not None
                ]
                if len(native_calls) != len(message.tool_calls):
                    raise LlmProtocolError()
                for canonical, original in zip(
                    message.tool_calls, native_calls, strict=True
                ):
                    if canonical.call_id:
                        native_ids[canonical.call_id] = original.id or None
                contents.extend(native_contents)
                continue
            parts = [types.Part(text=message.content)] if message.content else []
            for call in message.tool_calls:
                args = json.loads(call.arguments)
                if not isinstance(args, dict):
                    raise LlmProtocolError()
                parts.append(
                    types.Part(
                        function_call=types.FunctionCall(
                            name=call.name,
                            args=args,
                            id=call.call_id,
                        )
                    )
                )
            contents.append(types.Content(role="model", parts=parts))
        elif message.role == "tool":
            name = call_names.get(message.tool_call_id or "")
            if not name:
                raise LlmProtocolError()
            fr_part = types.Part(
                function_response=types.FunctionResponse(
                    id=native_ids.get(message.tool_call_id, message.tool_call_id),
                    name=name,
                    response={"result": message.content},
                )
            )
            if (
                contents
                and contents[-1].role == "user"
                and contents[-1].parts
                and all(p.function_response is not None for p in contents[-1].parts)
            ):
                contents[-1].parts.append(fr_part)
            else:
                contents.append(types.Content(role="user", parts=[fr_part]))
        elif message.role == "user":
            contents.append(
                types.Content(role="user", parts=[types.Part(text=message.content)])
            )
        else:
            raise LlmProtocolError()
    return contents, "\n\n".join(instructions)


def _extract_usage_metadata(obj) -> UsageMetrics | None:
    meta = getattr(obj, "usage_metadata", None)
    if meta is None:
        return None
    prompt = getattr(meta, "prompt_token_count", None)
    completion = getattr(meta, "candidates_token_count", None)
    total = getattr(meta, "total_token_count", None)
    thoughts = getattr(meta, "thoughts_token_count", None)
    has_prompt = type(prompt) is int
    has_completion = type(completion) is int
    if not has_prompt and not has_completion:
        return None
    prompt_val = max(0, prompt) if has_prompt else 0
    completion_val = max(0, completion) if has_completion else 0
    thoughts_val = max(0, thoughts) if type(thoughts) is int else 0
    total_val = (
        max(0, total)
        if type(total) is int
        else prompt_val + completion_val + thoughts_val
    )
    return UsageMetrics(
        prompt_tokens=prompt_val,
        completion_tokens=completion_val,
        total_tokens=total_val,
        thoughts_tokens=thoughts_val,
        is_estimated=False,
    )


def _reply(response: types.GenerateContentResponse, *, kind: str) -> ModelReply:
    candidates = response.candidates or []
    if len(candidates) != 1:
        raise LlmProtocolError()
    candidate = candidates[0]
    if candidate.finish_reason in ("MAX_TOKENS", "CONTINUATION"):
        raise ModelIncompleteError("provider_incomplete")
    if candidate.finish_reason != "STOP" or not candidate.content:
        raise LlmProtocolError()
    content = candidate.content.model_copy(deep=True)
    texts = []
    calls = []
    for part in content.parts or []:
        if part.thought:
            continue
        if part.function_call is not None:
            call = part.function_call
            if kind != "agent" or not call.name or not isinstance(call.args, dict):
                raise LlmProtocolError()
            # Correlate runner messages without modifying signed native parts.
            call_id = call.id or f"gemini-{uuid4().hex}"
            calls.append(
                ToolCall(
                    call_id,
                    call.name,
                    json.dumps(
                        call.args,
                        ensure_ascii=False,
                        separators=(",", ":"),
                        allow_nan=False,
                    ),
                )
            )
        elif part.text is not None:
            texts.append(part.text)
        elif _is_signature_only_part(part):
            continue
        else:
            raise LlmProtocolError()
    text = "".join(texts)
    if not text.strip() and not calls:
        raise LlmProtocolError()
    return ModelReply(
        text,
        tuple(calls),
        (
            {
                "provider": "gemini",
                "content": content.model_dump(mode="json", exclude_none=True),
            },
        ),
        usage=_extract_usage_metadata(response),
    )


class GeminiLlmProvider:
    def __init__(
        self,
        *,
        api_key: str,
        model: str = DEFAULT_GEMINI_CHAT_MODEL,
        thinking_level: str = "medium",
        client_factory: Callable | None = None,
        diagnostics: bool | None = None,
        reuse_client: bool | None = None,
    ) -> None:
        if (
            not isinstance(api_key, str)
            or not api_key.strip()
            or thinking_level not in ("low", "medium", "high")
        ):
            raise LlmConfigurationError("invalid_provider_config")
        self._api_key = api_key.strip()
        self._model = normalize_gemini_model(model)
        self._thinking_level = thinking_level.upper()
        self._client_factory = client_factory or genai.Client
        if diagnostics is not None and not isinstance(diagnostics, bool):
            raise LlmConfigurationError("invalid_provider_config")
        self._diagnostics = (
            os.environ.get("GEMINI_DIAGNOSTICS") == "1"
            if diagnostics is None
            else diagnostics
        )
        self._reuse_client = (
            (client_factory is None and not self._diagnostics)
            if reuse_client is None
            else bool(reuse_client)
        )
        self._cached_client = None
        self._cached_loop: asyncio.AbstractEventLoop | None = None

    async def aclose(self) -> None:
        """Close any cached genai.Client held for connection reuse."""
        client = self._cached_client
        cached_loop = self._cached_loop
        self._cached_client = None
        self._cached_loop = None
        if client is not None:
            try:
                current_loop = asyncio.get_running_loop()
                if cached_loop is current_loop and not cached_loop.is_closed():
                    await client.aio.aclose()
            finally:
                client.close()

    def close(self) -> None:
        """Synchronously close the sync half of any cached genai.Client."""
        client = self._cached_client
        self._cached_client = None
        self._cached_loop = None
        if client is not None:
            client.close()

    @staticmethod
    def _close_stale_client(client) -> None:
        """Dispose a cached client bound to a different/closed event loop.

        Closes the sync half and makes a best-effort attempt to release the
        async half (`client.aio`) from a short-lived private loop so its
        connection pool does not leak.
        """

        def _close_aio() -> None:
            try:
                asyncio.run(client.aio.aclose())
            except Exception:
                logger.debug("Stale Gemini aio client cleanup failed", exc_info=True)

        thread = threading.Thread(target=_close_aio, daemon=True)
        thread.start()
        thread.join(timeout=5.0)
        try:
            client.close()
        except Exception:
            logger.debug("Stale Gemini client close failed", exc_info=True)

    async def _acquire_client(self, *, timeout_seconds: float, diagnostic):
        if not self._reuse_client:
            return (
                self._create_client(
                    timeout_seconds=timeout_seconds, diagnostic=diagnostic
                ),
                True,
            )
        loop = asyncio.get_running_loop()
        if (
            self._cached_client is not None
            and self._cached_loop is loop
            and not loop.is_closed()
        ):
            return self._cached_client, False
        stale = self._cached_client
        if stale is not None:
            self._cached_client = None
            self._cached_loop = None
            await asyncio.to_thread(self._close_stale_client, stale)
            if self._cached_client is not None and self._cached_loop is loop:
                return self._cached_client, False
        client = self._create_client(
            timeout_seconds=timeout_seconds, diagnostic=diagnostic
        )
        self._cached_client = client
        self._cached_loop = loop
        return client, False

    async def generate(
        self,
        request: LlmRequest,
        *,
        timeout_seconds: float,
    ) -> ModelReply:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds < 0.001
        ):
            raise TimeoutError("LLM provider timed out")
        with GeminiAttemptDiagnostics(
            enabled=self._diagnostics,
            kind=request.kind,
            thinking=self._thinking_level,
            timeout_seconds=timeout_seconds,
            model=self._model,
        ) as diagnostic:
            return await self._generate(
                request, timeout_seconds=timeout_seconds, diagnostic=diagnostic
            )

    async def generate_stream(
        self,
        request: LlmRequest,
        *,
        timeout_seconds: float,
        on_delta: Callable[[str], None] | None = None,
    ) -> ModelReply:
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds < 0.001
        ):
            raise TimeoutError("LLM provider timed out")
        with GeminiAttemptDiagnostics(
            enabled=self._diagnostics,
            kind=request.kind,
            thinking=self._thinking_level,
            timeout_seconds=timeout_seconds,
            model=self._model,
        ) as diagnostic:
            return await self._generate_stream(
                request,
                timeout_seconds=timeout_seconds,
                diagnostic=diagnostic,
                on_delta=on_delta,
            )

    def _prepare_request(self, request: LlmRequest, diagnostic):
        try:
            with diagnostic.phase("serialize"):
                contents, instructions = _history(request.messages)
                config = types.GenerateContentConfig(
                    system_instruction=instructions or None,
                    max_output_tokens=2048 if request.kind == "rag" else 8192,
                    thinking_config=types.ThinkingConfig(
                        thinking_level=self._thinking_level
                    ),
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(
                        disable=True
                    ),
                    automatic_continuation=False,
                )
                if request.kind == "rag":
                    config.response_mime_type = "application/json"
                    config.response_json_schema = request.response_schema
                elif request.tools:
                    config.tools = [
                        types.Tool(
                            function_declarations=[
                                types.FunctionDeclaration(
                                    name=tool["name"],
                                    description=tool.get("description"),
                                    parameters_json_schema=tool.get("parameters"),
                                )
                                for tool in request.tools
                            ]
                        )
                    ]
                return contents, config
        except (ValueError, KeyError, TypeError):
            raise LlmProtocolError() from None

    def _create_client(self, *, timeout_seconds: float, diagnostic):
        try:
            with diagnostic.phase("client_setup"):
                return self._client_factory(
                    api_key=self._api_key,
                    vertexai=False,
                    http_options=types.HttpOptions(
                        timeout=int(timeout_seconds * 1000),
                        retry_options=types.HttpRetryOptions(attempts=1),
                        async_client_args=(
                            {"event_hooks": diagnostic.http_hooks()}
                            if self._diagnostics
                            else None
                        ),
                    ),
                )
        except Exception:
            raise LlmConfigurationError("invalid_provider_config") from None

    async def _evict_cached_client(self, client, diagnostic) -> None:
        if self._cached_client is client:
            self._cached_client = None
            self._cached_loop = None
        with diagnostic.phase("cleanup"):
            try:
                await client.aio.aclose()
            finally:
                client.close()

    async def _generate(self, request, *, timeout_seconds, diagnostic):
        contents, config = self._prepare_request(request, diagnostic)
        deadline = time.monotonic() + timeout_seconds
        for attempt in range(_MAX_RETRIES + 1):
            remaining = deadline - time.monotonic()
            if remaining < 0.001:
                raise TimeoutError("LLM provider timed out")
            attempt_timeout = min(remaining, _MAX_ATTEMPT_TIMEOUT_SECONDS)
            client, should_close = await self._acquire_client(
                timeout_seconds=attempt_timeout, diagnostic=diagnostic
            )
            retryable_exc: Exception | None = None
            try:
                with diagnostic.phase("generate"):
                    response = await client.aio.models.generate_content(
                        model=self._model,
                        contents=contents,
                        config=config,
                    )
                with diagnostic.phase("parse"):
                    return _reply(response, kind=request.kind)
            except errors.APIError as exc:
                if isinstance(exc.code, int) and 100 <= exc.code <= 599:
                    mapped = LlmHttpError(exc.code)
                    if _is_retryable_status(exc.code):
                        retryable_exc = mapped
                    else:
                        raise mapped from None
                else:
                    raise LlmProtocolError() from None
            except httpx.TimeoutException as exc:
                mapped_timeout = TimeoutError("LLM provider timed out")
                if _is_retryable_httpx_error(exc):
                    retryable_exc = mapped_timeout
                else:
                    raise mapped_timeout from None
            except httpx.HTTPError as exc:
                mapped_transport = LlmTransportError()
                if _is_retryable_httpx_error(exc):
                    retryable_exc = mapped_transport
                else:
                    raise mapped_transport from None
            except (ValidationError, ValueError, TypeError):
                raise LlmProtocolError() from None
            finally:
                if should_close:
                    with diagnostic.phase("cleanup"):
                        try:
                            await client.aio.aclose()
                        finally:
                            client.close()
                elif retryable_exc is not None:
                    await self._evict_cached_client(client, diagnostic)

            if retryable_exc is None:
                raise LlmProtocolError() from None
            remaining_after = deadline - time.monotonic()
            if (
                attempt >= _MAX_RETRIES
                or remaining_after < _MIN_RETRY_REMAINING_SECONDS
            ):
                raise retryable_exc from None
            delay = min(_retry_delay_seconds(attempt), max(0.0, remaining_after - 0.1))
            if delay > 0:
                await asyncio.sleep(delay)

    async def _generate_stream(
        self, request, *, timeout_seconds, diagnostic, on_delta=None
    ) -> ModelReply:
        contents, config = self._prepare_request(request, diagnostic)
        deadline = time.monotonic() + timeout_seconds
        for attempt in range(_MAX_RETRIES + 1):
            remaining = deadline - time.monotonic()
            if remaining < 0.001:
                raise TimeoutError("LLM provider timed out")
            attempt_timeout = min(remaining, _MAX_ATTEMPT_TIMEOUT_SECONDS)
            client, should_close = await self._acquire_client(
                timeout_seconds=attempt_timeout, diagnostic=diagnostic
            )
            emitted_delta = False
            retryable_exc: Exception | None = None
            try:
                raw_parts: list[types.Part] = []
                texts: list[str] = []
                calls: list[ToolCall] = []
                finish_reason = None
                stream_usage: UsageMetrics | None = None
                with diagnostic.phase("generate"):
                    stream = await client.aio.models.generate_content_stream(
                        model=self._model,
                        contents=contents,
                        config=config,
                    )
                    async for chunk in stream:
                        chunk_usage = _extract_usage_metadata(chunk)
                        if chunk_usage is not None:
                            stream_usage = chunk_usage
                        candidates = chunk.candidates or []
                        if len(candidates) > 1:
                            raise LlmProtocolError()
                        if not candidates:
                            continue
                        candidate = candidates[0]
                        if candidate.finish_reason is not None:
                            finish_reason = candidate.finish_reason
                        if candidate.content and candidate.content.parts:
                            for part in candidate.content.parts:
                                raw_parts.append(part.model_copy(deep=True))
                                if part.thought:
                                    continue
                                if part.function_call is not None:
                                    call = part.function_call
                                    if (
                                        request.kind != "agent"
                                        or not call.name
                                        or not isinstance(call.args, dict)
                                    ):
                                        raise LlmProtocolError()
                                    call_id = call.id or f"gemini-{uuid4().hex}"
                                    calls.append(
                                        ToolCall(
                                            call_id,
                                            call.name,
                                            json.dumps(
                                                call.args,
                                                ensure_ascii=False,
                                                separators=(",", ":"),
                                                allow_nan=False,
                                            ),
                                        )
                                    )
                                elif part.text is not None:
                                    texts.append(part.text)
                                    if part.text:
                                        emitted_delta = True
                                        if on_delta is not None:
                                            on_delta(part.text)
                                elif _is_signature_only_part(part):
                                    continue
                                else:
                                    raise LlmProtocolError()
                with diagnostic.phase("parse"):
                    if finish_reason in ("MAX_TOKENS", "CONTINUATION"):
                        raise ModelIncompleteError("provider_incomplete")
                    if finish_reason != "STOP":
                        raise LlmProtocolError()
                    text = "".join(texts)
                    if not text.strip() and not calls:
                        raise LlmProtocolError()
                    content = types.Content(role="model", parts=raw_parts)
                    return ModelReply(
                        text,
                        tuple(calls),
                        (
                            {
                                "provider": "gemini",
                                "content": content.model_dump(
                                    mode="json", exclude_none=True
                                ),
                            },
                        ),
                        usage=stream_usage,
                    )
            except errors.APIError as exc:
                if isinstance(exc.code, int) and 100 <= exc.code <= 599:
                    mapped = LlmHttpError(exc.code)
                    if not emitted_delta and _is_retryable_status(exc.code):
                        retryable_exc = mapped
                    else:
                        raise mapped from None
                else:
                    raise LlmProtocolError() from None
            except httpx.TimeoutException as exc:
                mapped_timeout = TimeoutError("LLM provider timed out")
                if not emitted_delta and _is_retryable_httpx_error(exc):
                    retryable_exc = mapped_timeout
                else:
                    raise mapped_timeout from None
            except httpx.HTTPError as exc:
                mapped_transport = LlmTransportError()
                if not emitted_delta and _is_retryable_httpx_error(exc):
                    retryable_exc = mapped_transport
                else:
                    raise mapped_transport from None
            except (ValidationError, ValueError, TypeError):
                raise LlmProtocolError() from None
            finally:
                if should_close:
                    with diagnostic.phase("cleanup"):
                        try:
                            await client.aio.aclose()
                        finally:
                            client.close()
                elif retryable_exc is not None:
                    await self._evict_cached_client(client, diagnostic)

            if retryable_exc is None:
                raise LlmProtocolError() from None
            remaining_after = deadline - time.monotonic()
            if (
                attempt >= _MAX_RETRIES
                or remaining_after < _MIN_RETRY_REMAINING_SECONDS
            ):
                raise retryable_exc from None
            delay = min(_retry_delay_seconds(attempt), max(0.0, remaining_after - 0.1))
            if delay > 0:
                await asyncio.sleep(delay)
