"""Request-local fallback, bounded time and unchanged canonical history."""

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


def session(factories, clock):
    return RequestLlmSession(factories, budget=LlmBudget(clock=clock))


def test_order_skip_missing_keys_and_fresh_request(
    clock, provider_builder, request_data, answer
):
    # Task4 filters keys; this seam receives only configured factories.
    groq, g, _ = provider_builder("groq", Outcome(answer))
    deepseek, d, _ = provider_builder("deepseek", Outcome(answer))
    assert session([deepseek, groq], clock).complete(request_data) is answer
    assert len(g.calls) == 1 and not d.calls
    gemini, first, _ = provider_builder("gemini", Outcome(answer))
    assert session([deepseek, groq, gemini], clock).complete(request_data) is answer
    assert len(first.calls) == 1


def test_sticky_provider_survives_second_model_call(
    clock, provider_builder, request_data, answer
):
    gemini, primary, _ = provider_builder("gemini", Outcome(LlmHttpError(429)))
    groq, fallback, factory = provider_builder("groq", Outcome(answer), Outcome(answer))
    active = session([gemini, groq], clock)
    active.complete(request_data)
    active.complete(request_data)
    assert len(primary.calls) == 1 and len(fallback.calls) == 2
    assert factory.calls == 1


@pytest.mark.parametrize("status", [429, 500, 503, 599])
def test_only_429_and_5xx_advance_cursor(
    status, clock, provider_builder, request_data, answer
):
    gemini, primary, _ = provider_builder("gemini", Outcome(LlmHttpError(status)))
    groq, fallback, _ = provider_builder("groq", Outcome(answer))
    assert session([gemini, groq], clock).complete(request_data) is answer
    assert len(primary.calls) == len(fallback.calls) == 1


@pytest.mark.parametrize(
    "error",
    [
        LlmHttpError(401),
        LlmHttpError(403),
        LlmHttpError(404),
        LlmProtocolError(),
        LlmTransportError(),
        TimeoutError("network timeout"),
        ModelIncompleteError("provider_incomplete"),
    ],
)
def test_terminal_failure_does_not_call_backup_or_repeat_failed_provider(
    error,
    clock,
    provider_builder,
    request_data,
    answer,
):
    gemini, primary, _ = provider_builder("gemini", Outcome(error))
    groq, backup, _ = provider_builder("groq", Outcome(answer))
    active = session([gemini, groq], clock)
    with pytest.raises(type(error)):
        active.complete(request_data)
    with pytest.raises(LlmUnavailableError):
        active.complete(request_data)
    assert len(primary.calls) == 1 and not backup.calls


def test_cumulative_budget_excludes_tool_gap(
    clock, provider_builder, request_data, answer
):
    gemini, _, _ = provider_builder("gemini", Outcome(LlmHttpError(429), elapsed=12))
    groq, fallback, _ = provider_builder(
        "groq", Outcome(answer, elapsed=8), Outcome(answer, elapsed=3)
    )
    budget = LlmBudget(clock=clock)
    active = RequestLlmSession([gemini, groq], budget=budget)
    active.complete(request_data)
    assert budget.remaining_seconds() == 10
    assert fallback.calls[0][1] == 18
    clock.advance(50)
    active.complete(request_data)
    assert fallback.calls[1][1] == 10
    assert budget.remaining_seconds() == 7


def test_remaining_is_not_reset(clock, provider_builder, request_data, answer):
    gemini, primary, _ = provider_builder(
        "gemini", Outcome(answer, elapsed=29), Outcome(answer, elapsed=1)
    )
    groq, backup, _ = provider_builder("groq", Outcome(answer))
    active = session([gemini, groq], clock)
    active.complete(request_data)
    with pytest.raises(LlmBudgetExceeded):
        active.complete(request_data)
    assert primary.calls[1][1] == 1
    with pytest.raises(LlmBudgetExceeded):
        active.complete(request_data)
    assert len(primary.calls) == 2 and not backup.calls


def test_late_result_is_discarded(clock, provider_builder, request_data, answer):
    gemini, provider, _ = provider_builder("gemini", Outcome(answer, elapsed=31))
    budget = LlmBudget(clock=clock)
    with pytest.raises(LlmBudgetExceeded):
        RequestLlmSession([gemini], budget=budget).complete(request_data)
    assert provider.closed == 1 and budget.remaining_seconds() == 0


def test_clients_close_on_failure(clock, provider_builder, request_data, answer):
    gemini, first, _ = provider_builder("gemini", Outcome(LlmHttpError(503)))
    groq, second, _ = provider_builder("groq", Outcome(answer))
    session([gemini, groq], clock).complete(request_data)
    assert first.closed == second.closed == 1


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
        [ProviderFactory("gemini", lambda: provider)], budget=LlmBudget(0.04)
    )
    started = monotonic()
    with pytest.raises(LlmBudgetExceeded):
        active.complete(request_data)
    assert monotonic() - started < 2
    assert provider.closed


def test_backup_validation_is_lazy(clock, provider_builder, request_data, answer):
    gemini, _, _ = provider_builder("gemini", Outcome(answer))
    broken = FactorySpy(error=LlmConfigurationError("invalid_provider_config"))
    active = session([gemini, ProviderFactory("groq", broken)], clock)
    assert active.complete(request_data) is answer
    assert broken.calls == 0


def test_selected_invalid_backup_is_terminal(
    clock, provider_builder, request_data, answer
):
    gemini, _, _ = provider_builder("gemini", Outcome(LlmHttpError(429)))
    broken = FactorySpy(error=LlmConfigurationError("invalid_provider_config"))
    deepseek, last, _ = provider_builder("deepseek", Outcome(answer))
    with pytest.raises(LlmConfigurationError) as error:
        session([gemini, ProviderFactory("groq", broken), deepseek], clock).complete(
            request_data
        )
    assert error.value.code == "invalid_provider_config"
    assert broken.calls == 1 and not last.calls


def test_empty_provider_list_is_missing_configuration(clock, request_data):
    with pytest.raises(LlmConfigurationError) as error:
        session([], clock).complete(request_data)
    assert error.value.code == "missing_credentials"


def test_all_retryable_failures_advance_once_then_report_unavailable(
    clock, provider_builder, request_data
):
    built = [
        provider_builder(name, Outcome(LlmHttpError(503)))
        for name in ["gemini", "groq", "deepseek"]
    ]
    with pytest.raises(LlmUnavailableError):
        session([item[0] for item in built], clock).complete(request_data)
    assert [len(item[1].calls) for item in built] == [1, 1, 1]


def test_history_and_sources_reach_fallback_unchanged(clock, provider_builder, answer):
    messages = (
        Message(
            "assistant",
            tool_calls=(
                ToolCall("call-1", "search_documents", '{"query":"deadline"}'),
            ),
            provider_items=({"provider": "gemini", "opaque": "signature"},),
        ),
        Message("tool", "[S1] approved source", tool_call_id="call-1"),
    )
    request = LlmRequest("agent", messages)
    gemini, _, _ = provider_builder("gemini", Outcome(LlmHttpError(500)))
    groq, fallback, _ = provider_builder("groq", Outcome(answer))
    session([gemini, groq], clock).complete(request)
    assert fallback.calls[0][0] is request and request.messages == messages


def test_factory_setup_time_consumes_budget(
    clock, provider_builder, request_data, answer
):
    _, provider, _ = provider_builder("gemini", Outcome(answer))

    def create():
        clock.advance(5)
        return provider

    budget = LlmBudget(clock=clock)
    RequestLlmSession([ProviderFactory("gemini", create)], budget=budget).complete(
        request_data
    )
    assert provider.calls[0][1] == 25 and budget.remaining_seconds() == 25


def test_unexpected_provider_error_is_sanitized(clock, provider_builder, request_data):
    gemini, _, _ = provider_builder(
        "gemini", Outcome(RuntimeError("api_key=SECRET source text"))
    )
    with pytest.raises(LlmUnavailableError) as error:
        session([gemini], clock).complete(request_data)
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


def test_duplicate_providers_cannot_sneak_in_retries(clock, provider_builder, answer):
    gemini, _, _ = provider_builder("gemini", Outcome(answer))
    with pytest.raises(ValueError):
        session([gemini, gemini], clock)


def test_independent_sessions_do_not_share_cursor_or_budget(request_data):
    barrier = Barrier(2)

    def execute():
        class Provider:
            async def generate(self, request, *, timeout_seconds):
                await asyncio.to_thread(barrier.wait, 3)
                return ModelReply(text="isolated")

        budget = LlmBudget()
        result = RequestLlmSession(
            [ProviderFactory("gemini", Provider)], budget=budget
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
