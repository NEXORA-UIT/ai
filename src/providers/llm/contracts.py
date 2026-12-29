"""Provider-neutral request and safe failures for the existing agent protocol."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Protocol

from src.agent.runner import Message, ModelReply

ProviderName = Literal["gemini", "openai", "deepseek"]
SUPPORTED_PROVIDER_NAMES = frozenset({"gemini", "openai", "deepseek"})


@dataclass(frozen=True)
class LlmRequest:
    kind: Literal["rag", "agent"]
    messages: tuple[Message, ...] = field(repr=False)
    tools: tuple[dict[str, object], ...] = field(default=(), repr=False)
    response_schema: dict[str, object] | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.kind not in ("rag", "agent"):
            raise ValueError("Unknown LLM request kind")
        if not isinstance(self.messages, tuple) or not all(
            isinstance(message, Message) for message in self.messages
        ):
            raise ValueError("LLM messages must be a tuple of Message records")
        if not isinstance(self.tools, tuple) or not all(
            isinstance(tool, dict) for tool in self.tools
        ):
            raise ValueError("LLM tools must be a tuple of definitions")
        if self.kind == "rag":
            if self.tools or not isinstance(self.response_schema, dict):
                raise ValueError("RAG requires JSON schema without tool mode")
        elif self.response_schema is not None:
            raise ValueError("Agent mode cannot also request a JSON schema")


class AsyncLlmProvider(Protocol):
    async def generate(
        self, request: LlmRequest, *, timeout_seconds: float
    ) -> ModelReply:
        """Perform one attempt; own and close its client, including on cancellation."""
        ...


@dataclass(frozen=True)
class ProviderFactory:
    name: ProviderName
    create: Callable[[], AsyncLlmProvider] = field(repr=False)

    def __post_init__(self) -> None:
        if self.name not in SUPPORTED_PROVIDER_NAMES or not callable(self.create):
            raise ValueError("Invalid LLM provider factory")


class LlmHttpError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        if type(status_code) is not int or not 100 <= status_code <= 599:
            raise ValueError("Invalid provider HTTP status")
        self.status_code = status_code
        super().__init__(f"LLM provider returned HTTP {status_code}")


class LlmConfigurationError(RuntimeError):
    def __init__(
        self, code: Literal["missing_credentials", "invalid_provider_config"]
    ) -> None:
        if code not in ("missing_credentials", "invalid_provider_config"):
            raise ValueError("Invalid LLM configuration error code")
        self.code = code
        super().__init__(code)


class LlmProtocolError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("LLM provider returned an invalid response")


class LlmTransportError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("LLM provider transport failed")


class LlmUnavailableError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("AI is temporarily unavailable. Please try again.")


class LlmBudgetExceeded(TimeoutError):
    def __init__(self) -> None:
        super().__init__("LLM request time budget exhausted")


class LlmCancelledError(RuntimeError):
    def __init__(self) -> None:
        super().__init__("LLM request was cancelled")
