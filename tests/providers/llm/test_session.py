"""Gemini-only requests, bounded active time and unchanged canonical history."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from threading import Barrier
from time import monotonic

import pytest

from src.agent.runner import (
    Limits,
    Message,
    ModelIncompleteError,
    ModelReply,
    RequestContext,
    ToolCall,
    run,
)
from src.agent.tools import TOOL_NAME
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    LlmBudgetExceeded,
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
    LlmUnavailableError,
    ProviderFactory,
)
from src.providers.llm.session import RequestLlmSession
from tests.providers.llm.conftest import FactorySpy, Outcome


def session(factory, clock):
    return RequestLlmSession(factory, budget=LlmBudget(clock=clock))


@pytest.mark.parametrize("status", [401, 403, 404, 429, 500, 503, 599])
def test_http_failure_is_terminal_without_retry(
    status, clock, provider_builder, request_data
):
    factory, provider, spy = provider_builder("gemini", Outcome(LlmHttpError(status)))
    active = session(factory, clock)
    with pytest.raises(LlmHttpError) as error:
        active.complete(request_data)
    assert error.value.status_code == status
    with pytest.raises(LlmUnavailableError):
        active.complete(request_data)
    assert len(provider.calls) == spy.calls == provider.closed == 1


@pytest.mark.parametrize(
    "error",
    [
        LlmProtocolError(),
        LlmTransportError(),
        TimeoutError("network timeout"),
        ModelIncompleteError("provider_incomplete"),
    ],
)
def test_other_failures_are_terminal(error, clock, provider_builder, request_data):
    factory, provider, _ = provider_builder("gemini", Outcome(error))
    active = session(factory, clock)
    with pytest.raises(type(error)):
        active.complete(request_data)
    with pytest.raises(LlmUnavailableError):
        active.complete(request_data)
    assert len(provider.calls) == provider.closed == 1


def test_new_question_can_succeed_after_previous_failure(
    clock, provider_builder, request_data, answer
):
    failed, first, _ = provider_builder(
        "gemini", Outcome(LlmHttpError(503), elapsed=12)
    )
    with pytest.raises(LlmHttpError):
        session(failed, clock).complete(request_data)
    healthy, second, _ = provider_builder("gemini", Outcome(answer))
    assert session(healthy, clock).complete(request_data) is answer
    assert len(first.calls) == len(second.calls) == 1
    assert second.calls[0][1] == 30


@pytest.mark.parametrize("name", ["groq", "anthropic"])
def test_non_gemini_factory_is_rejected(name):
    with pytest.raises(ValueError):
        ProviderFactory(name, lambda: None)


def test_provider_sequence_is_not_a_supported_fallback_interface(
    clock, provider_builder, answer
):
    factory, provider, spy = provider_builder("gemini", Outcome(answer))
    with pytest.raises(TypeError):
        session([factory], clock)
    assert spy.calls == 0 and not provider.calls


def test_provider_reused_across_successful_calls(
    clock, provider_builder, request_data, answer
):
    factory, provider, spy = provider_builder(
        "gemini", Outcome(answer), Outcome(answer)
    )
    active = session(factory, clock)
    active.complete(request_data)
    active.complete(request_data)
    assert len(provider.calls) == provider.closed == 2 and spy.calls == 1


def test_cumulative_budget_excludes_tool_gap(
    clock, provider_builder, request_data, answer
):
    factory, provider, _ = provider_builder(
        "gemini",
        Outcome(answer, elapsed=12),
        Outcome(answer, elapsed=8),
        Outcome(answer, elapsed=3),
    )
    budget = LlmBudget(clock=clock)
    active = RequestLlmSession(factory, budget=budget)
    active.complete(request_data)
    active.complete(request_data)
    assert budget.remaining_seconds() == 10
    assert provider.calls[1][1] == 18
    clock.advance(50)
    active.complete(request_data)
    assert provider.calls[2][1] == 10
    assert budget.remaining_seconds() == 7


def test_remaining_is_not_reset(clock, provider_builder, request_data, answer):
    factory, provider, _ = provider_builder(
        "gemini", Outcome(answer, elapsed=29), Outcome(answer, elapsed=1)
    )
    active = session(factory, clock)
    active.complete(request_data)
    with pytest.raises(LlmBudgetExceeded):
        active.complete(request_data)
    assert provider.calls[1][1] == 1
    with pytest.raises(LlmBudgetExceeded):
        active.complete(request_data)
    assert len(provider.calls) == 2


def test_late_result_is_discarded(clock, provider_builder, request_data, answer):
    factory, provider, _ = provider_builder("gemini", Outcome(answer, elapsed=31))
    budget = LlmBudget(clock=clock)
    with pytest.raises(LlmBudgetExceeded):
        RequestLlmSession(factory, budget=budget).complete(request_data)
    assert provider.closed == 1 and budget.remaining_seconds() == 0


def test_elapsed_deadline_cancels_and_awaits_cleanup(request_data):
    class SleepingProvider:
        closed = False

        async def generate(self, request, *, timeout_seconds):
            try:
                await asyncio.sleep(10)
                return ModelReply(text="too late")
            finally:
                self.closed = True

    provider = SleepingProvider()
    active = RequestLlmSession(
        ProviderFactory("gemini", lambda: provider), budget=LlmBudget(0.04)
    )
    started = monotonic()
    with pytest.raises(LlmBudgetExceeded):
        active.complete(request_data)
    assert monotonic() - started < 2 and provider.closed


def test_factory_is_lazy_and_invalid_factory_is_terminal(clock, request_data):
    broken = FactorySpy(error=LlmConfigurationError("invalid_provider_config"))
    active = session(ProviderFactory("gemini", broken), clock)
    assert broken.calls == 0
    with pytest.raises(LlmConfigurationError) as error:
        active.complete(request_data)
    assert error.value.code == "invalid_provider_config"
    with pytest.raises(LlmUnavailableError):
        active.complete(request_data)
    assert broken.calls == 1


def test_missing_gemini_factory_is_configuration_error(clock, request_data):
    with pytest.raises(LlmConfigurationError) as error:
        session(None, clock).complete(request_data)
    assert error.value.code == "missing_credentials"


def test_history_and_sources_reach_gemini_unchanged(clock, provider_builder, answer):
    messages = (
        Message(
            "assistant",
            tool_calls=(ToolCall("call-1", TOOL_NAME, '{"query":"deadline"}'),),
            provider_items=({"provider": "gemini", "opaque": "signature"},),
        ),
        Message("tool", "[S1] approved source", tool_call_id="call-1"),
    )
    request = LlmRequest("agent", messages)
    factory, provider, _ = provider_builder("gemini", Outcome(answer))
    session(factory, clock).complete(request)
    assert provider.calls[0][0] is request and request.messages == messages


def test_factory_setup_time_consumes_budget(
    clock, provider_builder, request_data, answer
):
    _, provider, _ = provider_builder("gemini", Outcome(answer))

    def create():
        clock.advance(5)
        return provider

    budget = LlmBudget(clock=clock)
    RequestLlmSession(ProviderFactory("gemini", create), budget=budget).complete(
        request_data
    )
    assert provider.calls[0][1] == 25 and budget.remaining_seconds() == 25


def test_unexpected_provider_error_is_sanitized(clock, provider_builder, request_data):
    factory, _, _ = provider_builder(
        "gemini", Outcome(RuntimeError("api_key=SECRET source text"))
    )
    with pytest.raises(LlmUnavailableError) as error:
        session(factory, clock).complete(request_data)
    assert "SECRET" not in str(error.value) and "source text" not in str(error.value)
    assert error.value.__suppress_context__


def test_request_is_frozen_and_modes_do_not_mix(request_data):
    with pytest.raises(FrozenInstanceError):
        request_data.kind = "rag"
    with pytest.raises(ValueError):
        LlmRequest(
            "rag", request_data.messages, tools=({"name": "tool"},), response_schema={}
        )
    with pytest.raises(ValueError):
        LlmRequest("agent", request_data.messages, response_schema={})


def test_independent_sessions_do_not_share_budget(request_data):
    barrier = Barrier(2)

    def execute():
        class Provider:
            async def generate(self, request, *, timeout_seconds):
                await asyncio.to_thread(barrier.wait, 3)
                return ModelReply(text="isolated")

        budget = LlmBudget()
        result = RequestLlmSession(
            ProviderFactory("gemini", Provider), budget=budget
        ).complete(request_data)
        return result.text, budget.remaining_seconds()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: execute(), range(2)))
    assert all(text == "isolated" and remaining > 25 for text, remaining in results)


def test_existing_runner_outer_deadline_still_applies(clock):
    class Model:
        def complete(self, messages, *, tools=None, tool=None):
            return ModelReply(
                tool_calls=(ToolCall("1", TOOL_NAME, '{"query":"deadline"}'),)
            )

    class Retriever:
        def search(self, query, *, board_id, top_k):
            clock.advance(50)
            return []

    result = run(
        question="deadline",
        context=RequestContext("request", "11111111-1111-4111-8111-111111111111"),
        model=Model(),
        retriever=Retriever(),
        limits=Limits(),
        clock=clock,
    )
    assert result.status == "budget_exhausted"
