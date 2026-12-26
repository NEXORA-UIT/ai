"""Request-local LLM configuration; never inspect or cache keys at import time."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic

from src.providers.gemini.client import (
    DEFAULT_GEMINI_CHAT_MODEL,
    GeminiLlmProvider,
    normalize_gemini_model,
)
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    AsyncLlmProvider,
    LlmConfigurationError,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession


class UnsupportedByokProviderError(ValueError):
    """Raised when a BYOK provider does not yet support agentic tool calling."""


@dataclass(frozen=True, repr=False)
class LlmRuntimeConfig:
    """Plain request-scoped BYOK credentials passed into the LLM factory."""

    provider: str
    api_key: str
    model_name: str | None = None
    fallback_provider: str | None = None
    fallback_model_name: str | None = None

    def __repr__(self) -> str:
        return (
            f"LlmRuntimeConfig(provider={self.provider!r}, "
            f"model_name={self.model_name!r}, api_key='***')"
        )


def resolve_llm_target(
    llm_config: LlmRuntimeConfig | None = None,
) -> tuple[str, str, str]:
    """Resolve (provider, model, api_key) without falling back to platform credentials."""
    if llm_config is None:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise LlmConfigurationError("missing_credentials")
        raw_model = os.environ.get("GEMINI_CHAT_MODEL")
        model = (
            DEFAULT_GEMINI_CHAT_MODEL
            if raw_model is None
            else normalize_gemini_model(raw_model)
        )
        return ("gemini", model, key)

    normalized_provider = llm_config.provider.strip().lower()
    if normalized_provider != "gemini":
        raise UnsupportedByokProviderError(
            f"BYOK provider '{normalized_provider}' does not yet support agentic "
            "tool-calling and streaming. Currently supported: gemini."
        )

    key = llm_config.api_key.strip()
    if not key:
        raise LlmConfigurationError("missing_credentials")

    model = (
        DEFAULT_GEMINI_CHAT_MODEL
        if not llm_config.model_name
        else normalize_gemini_model(llm_config.model_name)
    )
    return ("gemini", model, key)


def create_llm_session(
    *,
    clock: Callable[[], float] = monotonic,
    provider: AsyncLlmProvider | None = None,
    llm_config: LlmRuntimeConfig | None = None,
    thinking_level: str = "medium",
    budget_seconds: float = 30.0,
) -> RequestLlmSession:
    if provider is not None:
        factory = ProviderFactory("gemini", lambda: provider)
    else:
        provider_name, model, key = resolve_llm_target(llm_config)
        factory = ProviderFactory(
            provider_name,
            lambda: GeminiLlmProvider(
                api_key=key,
                model=model,
                thinking_level=thinking_level,
            ),
        )
    return RequestLlmSession(
        factory, budget=LlmBudget(max_seconds=budget_seconds, clock=clock)
    )
