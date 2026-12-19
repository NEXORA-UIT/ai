"""Request-local Gemini configuration; never inspect keys at import time."""

import os
from collections.abc import Callable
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


def create_llm_session(
    *,
    clock: Callable[[], float] = monotonic,
    provider: AsyncLlmProvider | None = None,
    thinking_level: str = "medium",
    budget_seconds: float = 30.0,
) -> RequestLlmSession:
    if provider is not None:
        factory = ProviderFactory("gemini", lambda: provider)
    else:
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise LlmConfigurationError("missing_credentials")
        raw_model = os.environ.get("GEMINI_CHAT_MODEL")
        model = (
            DEFAULT_GEMINI_CHAT_MODEL
            if raw_model is None
            else normalize_gemini_model(raw_model)
        )
        factory = ProviderFactory(
            "gemini",
            lambda: GeminiLlmProvider(
                api_key=key,
                model=model,
                thinking_level=thinking_level,
            ),
        )
    return RequestLlmSession(
        factory, budget=LlmBudget(max_seconds=budget_seconds, clock=clock)
    )
