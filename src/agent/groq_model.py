"""Synchronous Groq Responses adapter with request-local conversation history.

Provider items live in the runner's messages, never on the shared HTTP adapter.
No payloads are logged.
"""

import math
import os
from collections.abc import Sequence
from typing import Self

import httpx

from src.agent.runner import Message, ModelIncompleteError, ModelReply, ToolCall


class ProviderError(RuntimeError):
    """Provider transport, refusal or protocol failure with a safe error code."""

    def __init__(self, code: str, *, http_status: int | None = None) -> None:
        super().__init__(code)
        self.http_status = http_status


class GroqResponsesModel:
    """Implements Model.complete without an SDK or server-side conversation storage."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        timeout_seconds: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("GROQ_MODEL is required")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("GROQ_API_KEY is required")
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("GROQ_TIMEOUT_SECONDS must be finite and positive")
        self._model = model.strip()
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key.strip()}"},
            timeout=timeout_seconds,
            transport=transport,
            follow_redirects=False,
        )
        self.last_error_code: str | None = None
        self.last_http_status: int | None = None

    @classmethod
    def from_env(cls) -> Self:
        """Read process environment only; never load or print secret files."""
        return cls(
            model=os.environ.get("GROQ_MODEL", ""),
            api_key=os.environ.get("GROQ_API_KEY", ""),
            timeout_seconds=float(os.environ.get("GROQ_TIMEOUT_SECONDS", "20")),
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._client.close()

    def complete(
        self,
        messages: tuple[Message, ...],
        *,
        tools: Sequence[dict[str, object]] | None = None,
        tool: dict[str, object] | None = None,
    ) -> ModelReply:
        if tools is None and tool is None:
            raise ValueError("Either tools or tool must be provided")
        resolved_tools: Sequence[dict[str, object]]
        if tools is not None:
            resolved_tools = list(tools)
        else:
            assert tool is not None
            resolved_tools = [tool]

        self.last_error_code = None
        self.last_http_status = None
        try:
            return self._complete(messages, tools=resolved_tools)
        except ProviderError as exc:
            self.last_error_code = str(exc)
            self.last_http_status = exc.http_status
            raise
        except TimeoutError:
            self.last_error_code = "provider_timeout"
            raise
        except ModelIncompleteError:
            self.last_error_code = "provider_incomplete"
            raise
        except Exception:
            self.last_error_code = "provider_unexpected_error"
            raise ProviderError("provider_unexpected_error") from None

    def _complete(
        self,
        messages: tuple[Message, ...],
        *,
        tools: Sequence[dict[str, object]],
    ) -> ModelReply:
        inputs = []
        for message in messages:
            if message.role == "assistant" and message.provider_items:
                # Preserve provider ordering, reasoning and original function calls.
                inputs.extend(message.provider_items)
            elif message.role == "tool":
                inputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": message.tool_call_id,
                        "output": message.content,
                    }
                )
            elif message.tool_calls:
                raise ProviderError("invalid_session_history")
            else:
                inputs.append({"role": message.role, "content": message.content})
        try:
            response = self._client.post(
                "https://api.groq.com/openai/v1/responses",
                json={
                    "model": self._model,
                    "input": inputs,
                    "tools": [
                        {**t, "type": "function", "strict": False} for t in tools
                    ],
                    "tool_choice": "auto",
                    "max_output_tokens": 4096,
                },
            )
        except httpx.TimeoutException:
            raise TimeoutError("provider_timeout") from None
        except httpx.HTTPError:
            raise ProviderError("provider_transport_error") from None
        if not response.is_success:
            raise ProviderError("provider_http_error", http_status=response.status_code)
        try:
            data = response.json()
            reply = _parse_reply(data)
        except (ValueError, TypeError, KeyError):
            raise ProviderError("invalid_provider_response") from None
        return reply


def _parse_reply(data: object) -> ModelReply:
    if not isinstance(data, dict):
        raise ProviderError("invalid_provider_response")
    status = data.get("status")
    if status in ("incomplete", "in_progress", "queued", "cancelled"):
        raise ModelIncompleteError("provider_incomplete")
    if status != "completed" or data.get("error") is not None:
        raise ProviderError("provider_response_failed")
    output = data.get("output")
    if not isinstance(output, list) or not output:
        raise ProviderError("invalid_provider_response")
    texts = []
    calls = []
    for item in output:
        if not isinstance(item, dict):
            raise ProviderError("invalid_provider_response")
        item_status = item.get("status")
        if item_status in ("incomplete", "in_progress", "queued", "cancelled"):
            raise ModelIncompleteError("provider_incomplete")
        if item_status not in (None, "completed"):
            raise ProviderError("invalid_provider_response")
        kind = item.get("type")
        if kind == "function_call":
            for key in ("call_id", "name", "arguments"):
                if not isinstance(item.get(key), str) or not item[key].strip():
                    raise ProviderError("invalid_provider_response")
            calls.append(ToolCall(item["call_id"], item["name"], item["arguments"]))
        elif kind == "message":
            if item.get("role") != "assistant" or not isinstance(
                item.get("content"), list
            ):
                raise ProviderError("invalid_provider_response")
            for part in item["content"]:
                if not isinstance(part, dict):
                    raise ProviderError("invalid_provider_response")
                if part.get("type") == "refusal":
                    raise ProviderError("provider_refusal")
                if part.get("type") != "output_text" or not isinstance(
                    part.get("text"), str
                ):
                    raise ProviderError("invalid_provider_response")
                texts.append(part["text"])
        elif kind != "reasoning":
            raise ProviderError("unsupported_provider_output")
    if not calls and not texts:
        raise ProviderError("invalid_provider_response")
    return ModelReply("".join(texts), tuple(calls), tuple(output))
