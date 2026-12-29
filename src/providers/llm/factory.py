"""Request-local LLM configuration; never inspect or cache keys at import time."""

from __future__ import annotations

import logging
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
from src.providers.openai_compat.client import (
    DEFAULT_MODELS as OPENAI_COMPAT_DEFAULT_MODELS,
)
from src.providers.openai_compat.client import (
    OpenAiCompatibleLlmProvider,
    normalize_openai_compat_model,
)

SUPPORTED_BYOK_PROVIDERS = ("gemini", "deepseek", "openai")
logger = logging.getLogger("uvicorn.error")


class UnsupportedByokProviderError(ValueError):
    """Raised when a BYOK provider is not supported."""


@dataclass(frozen=True, repr=False)
class LlmRuntimeConfig:
    """Plain request-scoped BYOK credentials passed into the LLM factory."""

    provider: str
    api_key: str
    model_name: str | None = None
    fallback_provider: str | None = None
    fallback_model_name: str | None = None
    fallback_api_key: str | None = None

    def __repr__(self) -> str:
        return (
            f"LlmRuntimeConfig(provider={self.provider!r}, "
            f"model_name={self.model_name!r}, api_key='***')"
        )


def _normalize_provider_model(provider: str, model_name: str | None) -> str:
    if provider == "gemini":
        return (
            DEFAULT_GEMINI_CHAT_MODEL
            if not model_name
            else normalize_gemini_model(model_name)
        )
    raw = (model_name or "").strip() or OPENAI_COMPAT_DEFAULT_MODELS[provider]
    return normalize_openai_compat_model(provider, raw)


def resolve_llm_target(
    llm_config: LlmRuntimeConfig | None = None,
) -> tuple[str, str, str]:
    """Resolve (provider, model, api_key) without platform credential fallback."""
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
    if normalized_provider not in SUPPORTED_BYOK_PROVIDERS:
        raise UnsupportedByokProviderError(
            f"BYOK provider '{normalized_provider}' is not supported. "
            f"Supported providers: {', '.join(SUPPORTED_BYOK_PROVIDERS)}."
        )

    key = llm_config.api_key.strip()
    if not key:
        raise LlmConfigurationError("missing_credentials")

    model = _normalize_provider_model(normalized_provider, llm_config.model_name)
    return (normalized_provider, model, key)


def _build_provider_factory(
    provider_name: str,
    model: str,
    key: str,
    *,
    thinking_level: str,
) -> ProviderFactory:
    if provider_name == "gemini":
        return ProviderFactory(
            "gemini",
            lambda: GeminiLlmProvider(
                api_key=key,
                model=model,
                thinking_level=thinking_level,
            ),
        )
    return ProviderFactory(
        provider_name,
        lambda: OpenAiCompatibleLlmProvider(
            provider=provider_name,
            api_key=key,
            model=model,
        ),
    )


def create_llm_session(
    *,
    clock: Callable[[], float] = monotonic,
    provider: AsyncLlmProvider | None = None,
    llm_config: LlmRuntimeConfig | None = None,
    thinking_level: str = "medium",
    budget_seconds: float = 30.0,
) -> RequestLlmSession:
    fallback_factory: ProviderFactory | None = None
    primary_target: tuple[str, str] | None = None
    fallback_target: tuple[str, str] | None = None
    if provider is not None:
        factory = ProviderFactory("gemini", lambda: provider)
    else:
        provider_name, model, key = resolve_llm_target(llm_config)
        primary_target = (provider_name, model)
        factory = _build_provider_factory(
            provider_name, model, key, thinking_level=thinking_level
        )
        if llm_config is not None and llm_config.fallback_provider:
            fb_provider = llm_config.fallback_provider.strip().lower()
            fb_key = (llm_config.fallback_api_key or "").strip()
            if fb_provider not in SUPPORTED_BYOK_PROVIDERS:
                logger.warning(
                    "Ignoring unsupported fallback BYOK provider '%s'", fb_provider
                )
            elif not fb_key:
                logger.warning(
                    "Skipping fallback BYOK provider '%s' "
                    "because fallback_api_key is missing",
                    fb_provider,
                )
            else:
                fb_model = _normalize_provider_model(
                    fb_provider, llm_config.fallback_model_name
                )
                fallback_target = (fb_provider, fb_model)
                fallback_factory = _build_provider_factory(
                    fb_provider, fb_model, fb_key, thinking_level=thinking_level
                )
        elif llm_config is None:
            raw_fb_model = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
            if raw_fb_model:
                try:
                    fb_model = normalize_gemini_model(raw_fb_model)
                except LlmConfigurationError:
                    logger.warning(
                        "Ignoring invalid GEMINI_FALLBACK_MODEL configuration"
                    )
                else:
                    if fb_model != model:
                        fallback_target = ("gemini", fb_model)
                        fallback_factory = _build_provider_factory(
                            "gemini", fb_model, key, thinking_level=thinking_level
                        )
    return RequestLlmSession(
        factory,
        budget=LlmBudget(max_seconds=budget_seconds, clock=clock),
        fallback_factory=fallback_factory,
        primary_target=primary_target,
        fallback_target=fallback_target,
    )
