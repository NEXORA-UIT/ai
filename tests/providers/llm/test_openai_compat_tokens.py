"""Tests for OpenAI-compatible max_completion_tokens selection (o1/o3/o4/gpt-5*)."""

from __future__ import annotations

import json

import httpx
import pytest

from src.agent.runner import Message
from src.providers.llm.contracts import LlmRequest
from src.providers.openai_compat.client import OpenAiCompatibleLlmProvider


@pytest.mark.parametrize(
    "provider,model,expected_key",
    [
        ("openai", "gpt-5", "max_completion_tokens"),
        ("openai", "gpt-5-mini", "max_completion_tokens"),
        ("openai", "gpt-5.1", "max_completion_tokens"),
        ("openai", "o3-mini", "max_completion_tokens"),
        ("openai", "gpt-4o-mini", "max_tokens"),
        ("deepseek", "deepseek-chat", "max_tokens"),
        ("deepseek", "gpt-5", "max_tokens"),
    ],
)
def test_openai_compat_token_limit_key(
    provider: str, model: str, expected_key: str
) -> None:
    req = LlmRequest(
        kind="agent",
        messages=(Message(role="user", content="hi"),),
        tools=(),
    )
    client = OpenAiCompatibleLlmProvider(
        provider=provider,
        api_key="test-key",
        model=model,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    payload = client._build_payload(req, stream=False)
    other_key = (
        "max_tokens"
        if expected_key == "max_completion_tokens"
        else "max_completion_tokens"
    )
    assert expected_key in payload
    assert other_key not in payload
    assert json.dumps(payload)
