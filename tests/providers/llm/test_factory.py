"""Gemini-only environment selection without network or client startup."""

import pytest

from src.agent.runner import ModelReply
from src.providers.gemini.client import DEFAULT_GEMINI_CHAT_MODEL
from src.providers.llm import factory
from src.providers.llm.contracts import LlmConfigurationError, LlmRequest
from src.providers.llm.factory import create_llm_session


@pytest.mark.parametrize("key", [None, "", "  "])
def test_missing_gemini_key_cannot_use_legacy_credentials(monkeypatch, key):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    if key is not None:
        monkeypatch.setenv("GEMINI_API_KEY", key)
    monkeypatch.setenv("GROQ_API_KEY", "legacy")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "legacy")
    with pytest.raises(LlmConfigurationError) as error:
        create_llm_session()
    assert error.value.code == "missing_credentials"


@pytest.mark.parametrize(
    "model",
    ["", "  ", "other", "gpt-4o", "llama-3.3-70b", "gemini-", "gemini-2.5/bad"],
)
def test_invalid_model_is_typed_configuration(monkeypatch, model):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", model)
    with pytest.raises(LlmConfigurationError) as error:
        create_llm_session()
    assert error.value.code == "invalid_provider_config"
    assert "synthetic-key" not in str(error.value)


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, DEFAULT_GEMINI_CHAT_MODEL),
        ("gemini-3.8-flash", "gemini-3.8-flash"),
        (" gemini-4-hydrogen ", "gemini-4-hydrogen"),
        ("gemini-2.5-flash", "gemini-2.5-flash"),
    ],
)
def test_factory_reads_configured_gemini_model_from_env(
    monkeypatch, request_data, configured, expected
):
    captured = []

    class RecordingProvider:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        async def generate(self, request, *, timeout_seconds):
            return ModelReply("ok")

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    if configured is None:
        monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)
    else:
        monkeypatch.setenv("GEMINI_CHAT_MODEL", configured)
    monkeypatch.setattr(factory, "GeminiLlmProvider", RecordingProvider)

    reply = create_llm_session().complete(request_data)
    assert reply.text == "ok"
    assert captured == [
        {"api_key": "synthetic-key", "model": expected, "thinking_level": "medium"}
    ]


def test_factory_creates_no_sdk_client_until_attempt(monkeypatch):
    from google import genai

    monkeypatch.setenv("GEMINI_API_KEY", " synthetic-key ")
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)
    monkeypatch.setattr(genai, "Client", lambda **kw: pytest.fail("client created"))
    first, second = create_llm_session(), create_llm_session()
    assert first is not second


def test_explicit_provider_injection_needs_no_env(monkeypatch, request_data):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    class Provider:
        async def generate(self, request, *, timeout_seconds):
            assert isinstance(request, LlmRequest) and timeout_seconds > 0
            return ModelReply("injected")

    assert (
        create_llm_session(provider=Provider()).complete(request_data).text
        == "injected"
    )


def test_factory_forwards_thinking_level_and_budget_seconds(monkeypatch, request_data):
    captured = []
    timeouts = []

    class RecordingProvider:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        async def generate(self, request, *, timeout_seconds):
            timeouts.append(timeout_seconds)
            return ModelReply("ok")

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.delenv("GEMINI_CHAT_MODEL", raising=False)
    monkeypatch.setattr(factory, "GeminiLlmProvider", RecordingProvider)

    reply = create_llm_session(thinking_level="low", budget_seconds=45.0).complete(
        request_data
    )
    assert reply.text == "ok"
    assert captured[0]["thinking_level"] == "low"
    assert 40.0 < timeouts[0] <= 45.0


def test_factory_wires_platform_fallback_model_only_when_configured_and_different(
    monkeypatch,
):
    from src.providers.llm.factory import LlmRuntimeConfig

    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")

    session = create_llm_session(llm_config=None)
    assert session._fallback_target == ("gemini", "gemini-2.5-flash")
    assert session._fallback_factory is not None

    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    same_session = create_llm_session(llm_config=None)
    assert same_session._fallback_factory is None

    monkeypatch.setenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash")
    byok_session = create_llm_session(
        llm_config=LlmRuntimeConfig(provider="gemini", api_key="byok-key")
    )
    assert byok_session._fallback_factory is None
