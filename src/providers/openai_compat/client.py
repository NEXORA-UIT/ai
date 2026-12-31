"""OpenAI-compatible async LLM provider (OpenAI & DeepSeek) with tool calling."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import httpx

from src.agent.runner import (
    Message,
    ModelIncompleteError,
    ModelReply,
    ToolCall,
    UsageMetrics,
)
from src.providers.llm.contracts import (
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
)

OPENAI_COMPAT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "deepseek": "https://api.deepseek.com/v1",
}

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "deepseek": "deepseek-chat",
}

_REASONING_MODEL_RE = re.compile(r"^(?:o1|o3|o4|gpt-5)(?:$|[-_.])", re.IGNORECASE)
_VALID_COMPAT_MODEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")
_VALID_STREAM_FINISH_REASONS = frozenset({"stop", "tool_calls"})


def normalize_openai_compat_model(provider: str, model: object) -> str:
    """Validate OpenAI/DeepSeek model identifiers."""
    if not isinstance(model, str):
        raise LlmConfigurationError("invalid_provider_config")
    normalized = model.strip()
    if not _VALID_COMPAT_MODEL_RE.fullmatch(normalized):
        raise LlmConfigurationError("invalid_provider_config")
    return normalized


def _to_openai_messages(messages: tuple[Message, ...]) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "system":
            converted.append({"role": "system", "content": msg.content})
        elif msg.role == "user":
            converted.append({"role": "user", "content": msg.content})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.content or None,
            }
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.call_id or f"call_{uuid4().hex[:12]}",
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in msg.tool_calls
                ]
            converted.append(entry)
        elif msg.role == "tool":
            converted.append(
                {
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "",
                    "content": msg.content,
                }
            )
    return converted


def _to_openai_tools(tools: tuple[dict[str, object], ...]) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool.get("description", ""),
                "parameters": tool.get(
                    "parameters", {"type": "object", "properties": {}}
                ),
            },
        }
        for tool in tools
    ]


def _extract_openai_usage(usage_obj: Any) -> UsageMetrics | None:
    if not isinstance(usage_obj, dict):
        return None
    prompt = usage_obj.get("prompt_tokens")
    completion = usage_obj.get("completion_tokens")
    total = usage_obj.get("total_tokens")
    has_prompt = type(prompt) is int
    has_completion = type(completion) is int
    if not has_prompt and not has_completion:
        return None
    p = max(0, prompt) if has_prompt else 0
    c = max(0, completion) if has_completion else 0
    details = usage_obj.get("completion_tokens_details")
    raw_reasoning = (
        details.get("reasoning_tokens") if isinstance(details, dict) else None
    )
    reasoning = max(0, raw_reasoning) if type(raw_reasoning) is int else 0
    t = max(0, total) if type(total) is int else p + c
    return UsageMetrics(
        prompt_tokens=p,
        completion_tokens=c,
        total_tokens=t,
        thoughts_tokens=reasoning,
        is_estimated=False,
    )


def _map_stream_error(error_obj: Any) -> Exception:
    if isinstance(error_obj, dict):
        code = str(error_obj.get("code") or "").lower()
        err_type = str(error_obj.get("type") or "").lower()
        if "rate_limit" in code or "rate_limit" in err_type or code == "429":
            return LlmHttpError(429)
        if "overloaded" in code or "server_error" in err_type or code == "503":
            return LlmHttpError(503)
    return LlmProtocolError()


class OpenAiCompatibleLlmProvider:
    """Async provider speaking OpenAI Chat Completions API for OpenAI and DeepSeek."""

    def __init__(
        self,
        *,
        provider: str,
        api_key: str,
        model: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        normalized_provider = provider.strip().lower()
        if normalized_provider not in OPENAI_COMPAT_BASE_URLS:
            raise LlmConfigurationError("invalid_provider_config")
        if not isinstance(api_key, str) or not api_key.strip():
            raise LlmConfigurationError("invalid_provider_config")
        self._provider = normalized_provider
        self._base_url = OPENAI_COMPAT_BASE_URLS[normalized_provider]
        self._api_key = api_key.strip()
        raw_model = (model or "").strip() or DEFAULT_MODELS[normalized_provider]
        self._model = normalize_openai_compat_model(normalized_provider, raw_model)
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._client is not None
            and not self._client.is_closed
            and self._client_loop is loop
        ):
            return self._client
        if (
            self._client is not None
            and not self._client.is_closed
            and self._client_loop is not None
            and not self._client_loop.is_closed()
        ):
            try:
                await self._client.aclose()
            except Exception:
                pass
        self._client = httpx.AsyncClient(
            transport=self._transport, follow_redirects=False
        )
        self._client_loop = loop
        return self._client

    async def aclose(self) -> None:
        if (
            self._client is not None
            and not self._client.is_closed
            and (self._client_loop is None or not self._client_loop.is_closed())
        ):
            await self._client.aclose()
        self._client = None
        self._client_loop = None

    def _uses_max_completion_tokens(self) -> bool:
        return self._provider == "openai" and bool(
            _REASONING_MODEL_RE.match(self._model)
        )

    def _build_payload(self, request: LlmRequest, *, stream: bool) -> dict[str, Any]:
        token_limit = 2048 if request.kind == "rag" else 4096
        token_key = (
            "max_completion_tokens"
            if self._uses_max_completion_tokens()
            else "max_tokens"
        )
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _to_openai_messages(request.messages),
            token_key: token_limit,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if request.kind == "rag":
            payload["response_format"] = {"type": "json_object"}
        elif request.tools:
            payload["tools"] = _to_openai_tools(request.tools)
            payload["tool_choice"] = "auto"
        return payload

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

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

        payload = self._build_payload(request, stream=False)
        try:
            client = await self._get_client()
            resp = await client.post(
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=timeout_seconds,
            )
        except httpx.TimeoutException:
            raise TimeoutError("LLM provider timed out") from None
        except httpx.HTTPError:
            raise LlmTransportError() from None

        if resp.status_code >= 400:
            raise LlmHttpError(resp.status_code)

        try:
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise LlmProtocolError()
            choice = choices[0]
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                raise ModelIncompleteError("provider_incomplete")
            if (
                finish_reason is not None
                and finish_reason not in _VALID_STREAM_FINISH_REASONS
            ):
                raise LlmProtocolError()
            message = choice.get("message") or {}
            text = message.get("content") or ""
            calls: list[ToolCall] = []
            for raw_call in message.get("tool_calls") or []:
                fn = raw_call.get("function") or {}
                name = fn.get("name")
                arguments = fn.get("arguments")
                if not isinstance(name, str) or not name:
                    raise LlmProtocolError()
                arg_str = (
                    arguments
                    if isinstance(arguments, str)
                    else json.dumps(arguments or {}, ensure_ascii=False)
                )
                calls.append(
                    ToolCall(
                        call_id=raw_call.get("id") or f"{self._provider}-{uuid4().hex}",
                        name=name,
                        arguments=arg_str,
                    )
                )
            if not text.strip() and not calls:
                raise LlmProtocolError()
            return ModelReply(
                text=text,
                tool_calls=tuple(calls),
                usage=_extract_openai_usage(data.get("usage")),
            )
        except (LlmProtocolError, ModelIncompleteError):
            raise
        except Exception:
            raise LlmProtocolError() from None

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

        payload = self._build_payload(request, stream=True)
        texts: list[str] = []
        tool_call_buffers: dict[int, dict[str, str]] = {}
        finish_reason: str | None = None
        usage: UsageMetrics | None = None

        try:
            client = await self._get_client()
            async with client.stream(
                "POST",
                f"{self._base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
                timeout=timeout_seconds,
            ) as resp:
                    if resp.status_code >= 400:
                        raise LlmHttpError(resp.status_code)
                    async for raw_line in resp.aiter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if not isinstance(chunk, dict):
                            raise LlmProtocolError()
                        if "error" in chunk and chunk["error"] is not None:
                            raise _map_stream_error(chunk["error"])
                        chunk_usage = _extract_openai_usage(chunk.get("usage"))
                        if chunk_usage is not None:
                            usage = chunk_usage
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        content_piece = delta.get("content")
                        if isinstance(content_piece, str) and content_piece:
                            texts.append(content_piece)
                            if on_delta is not None:
                                on_delta(content_piece)
                        for tc_delta in delta.get("tool_calls") or []:
                            if not isinstance(tc_delta, dict):
                                raise LlmProtocolError()
                            raw_idx = tc_delta.get("index")
                            if type(raw_idx) is not int or raw_idx < 0:
                                raise LlmProtocolError()
                            buf = tool_call_buffers.setdefault(
                                raw_idx, {"id": "", "name": "", "arguments": ""}
                            )
                            if tc_delta.get("id"):
                                buf["id"] = str(tc_delta["id"])
                            fn_delta = tc_delta.get("function") or {}
                            if fn_delta.get("name"):
                                buf["name"] += str(fn_delta["name"])
                            if fn_delta.get("arguments"):
                                buf["arguments"] += str(fn_delta["arguments"])
        except (LlmHttpError, LlmProtocolError, ModelIncompleteError):
            raise
        except httpx.TimeoutException:
            raise TimeoutError("LLM provider timed out") from None
        except httpx.HTTPError:
            raise LlmTransportError() from None
        except Exception:
            raise LlmProtocolError() from None

        if finish_reason == "length":
            raise ModelIncompleteError("provider_incomplete")
        if finish_reason not in _VALID_STREAM_FINISH_REASONS:
            raise LlmProtocolError()

        calls: list[ToolCall] = []
        for idx in sorted(tool_call_buffers):
            buf = tool_call_buffers[idx]
            if not buf["name"]:
                raise LlmProtocolError()
            calls.append(
                ToolCall(
                    call_id=buf["id"] or f"{self._provider}-{uuid4().hex}",
                    name=buf["name"],
                    arguments=buf["arguments"] or "{}",
                )
            )
        text = "".join(texts)
        if not text.strip() and not calls:
            raise LlmProtocolError()
        return ModelReply(text=text, tool_calls=tuple(calls), usage=usage)
