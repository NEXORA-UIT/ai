"""Imports and health must never create an LLM client, even with a key."""

import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "entry",
    [
        "src.providers.llm.factory",
        "src.providers.llm.adapters",
        "src.providers.llm.contracts",
        "src.providers.gemini.client",
        "src.main",
    ],
)
def test_import_and_health_do_not_create_llm_client(entry):
    script = """
import importlib, sys
from google import genai

def forbidden(**kwargs):
    raise AssertionError('LLM client created during import/health')

genai.Client = forbidden
importlib.import_module(sys.argv[1])
from src.agent import chat_with_agent, AgentModelConfigurationError
assert callable(chat_with_agent)
assert issubclass(AgentModelConfigurationError, RuntimeError)
from src.providers.llm.factory import create_llm_session
from src.main import create_app
from fastapi.testclient import TestClient
create_llm_session()
with TestClient(create_app()) as client:
    assert client.get('/health').json() == {'status':'ok'}
print('import-health-no-llm-client: PASS')
"""
    env = os.environ.copy()
    env.update(
        GEMINI_API_KEY="synthetic-key",
        GEMINI_CHAT_MODEL="gemini-3.5-flash-lite",
        AI_WARMUP_MODELS="0",
        RUN_CLOUD_TESTS="0",
    )
    result = subprocess.run(
        [sys.executable, "-c", script, entry],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "import-health-no-llm-client: PASS" in result.stdout
