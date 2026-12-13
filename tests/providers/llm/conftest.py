"""Control-flow doubles; no network, SDK, keys or database."""

import os
from collections import deque
from dataclasses import dataclass

import pytest

from src.agent.runner import Message, ModelReply
from src.providers.llm.contracts import LlmRequest, ProviderFactory


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


@dataclass
class Outcome:
    result: object
    elapsed: float = 0.0


class FakeAsyncProvider:
    def __init__(self, name, clock, *outcomes):
        self.name, self.clock = name, clock
        self.outcomes = deque(outcomes)
        self.calls = []
        self.closed = 0

    async def generate(self, request, *, timeout_seconds):
        self.calls.append((request, timeout_seconds))
        outcome = self.outcomes.popleft()
        try:
            self.clock.advance(outcome.elapsed)
            if isinstance(outcome.result, BaseException):
                raise outcome.result
            return outcome.result
        finally:
            self.closed += 1  # Models client cleanup owned by generate.


class FactorySpy:
    def __init__(self, provider=None, *, error=None):
        self.provider, self.error = provider, error
        self.calls = 0

    def __call__(self):
        self.calls += 1
        if self.error:
            raise self.error
        return self.provider


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def request_data():
    return LlmRequest("agent", (Message("user", "Summarize this Board."),))


@pytest.fixture
def provider_builder(clock):
    def build(name, *outcomes):
        provider = FakeAsyncProvider(name, clock, *outcomes)
        spy = FactorySpy(provider)
        return ProviderFactory(name, spy), provider, spy

    return build


@pytest.fixture
def answer():
    return ModelReply(text="**Board summary:** one overdue card [C1].")


def require_cloud_opt_in():
    """Keys alone never authorize paid calls from the test suite."""
    if os.environ.get("RUN_CLOUD_TESTS") != "1":
        pytest.skip("Live LLM tests require explicit RUN_CLOUD_TESTS=1")
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        pytest.skip("Live LLM tests require a configured Gemini key")


@pytest.fixture
def cloud_llm_opt_in():
    require_cloud_opt_in()
