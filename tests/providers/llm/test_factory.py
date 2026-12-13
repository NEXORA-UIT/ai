"""Gemini-only environment selection without network or client startup."""

import pytest

from src.agent.runner import ModelReply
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


@pytest.mark.parametrize("model", ["", "gemini-2.5-flash", "other"])
def test_invalid_model_is_typed_configuration(monkeypatch, model):
    monkeypatch.setenv("GEMINI_API_KEY", "synthetic-key")
    monkeypatch.setenv("GEMINI_CHAT_MODEL", model)
    with pytest.raises(LlmConfigurationError) as error:
        create_llm_session()
    assert error.value.code == "invalid_provider_config"
    assert "synthetic-key" not in str(error.value)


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
