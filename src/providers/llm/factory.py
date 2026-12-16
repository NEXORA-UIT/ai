"""Request-local Gemini configuration; never inspect keys at import time."""

import os
from collections.abc import Callable
from time import monotonic

from src.providers.gemini.client import GeminiLlmProvider
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    AsyncLlmProvider,
    LlmConfigurationError,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession


def create_llm_session(
    *,
    clock: Callable[[], float] = monotonic,
    provider: AsyncLlmProvider | None = None,
) -> RequestLlmSession:
    if provider is not None:
        factory = ProviderFactory("gemini", lambda: provider)
    else:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        model = os.environ.get("GEMINI_CHAT_MODEL", "gemini-4-hydrogen").strip()
        if not key:
            raise LlmConfigurationError("missing_credentials")
        if model != "gemini-4-hydrogen":
            raise LlmConfigurationError("invalid_provider_config")
        factory = ProviderFactory(
            "gemini",
            lambda: GeminiLlmProvider(
                api_key=key,
                model=model,
                thinking_level="medium",
            ),
        )
    return RequestLlmSession(factory, budget=LlmBudget(clock=clock))
