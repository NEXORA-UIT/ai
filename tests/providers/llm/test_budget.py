"""Only active LLM elapsed time consumes the per-question budget."""

import math

import pytest

from src.providers.llm.budget import LlmBudget


def test_default_budget_is_thirty_seconds_and_tool_gap_is_not_charged(clock):
    budget = LlmBudget(clock=clock)
    assert budget.remaining_seconds() == 30
    budget.charge(12)
    clock.advance(50)
    assert budget.remaining_seconds() == 18
    budget.charge(8)
    assert budget.remaining_seconds() == 10


def test_charge_clamps_remaining_to_zero():
    budget = LlmBudget()
    budget.charge(31)
    assert budget.remaining_seconds() == 0


@pytest.mark.parametrize("value", [0, -1, True, "30", math.inf, math.nan])
def test_invalid_max_budget_is_rejected(value):
    with pytest.raises(ValueError):
        LlmBudget(value)


@pytest.mark.parametrize("value", [-1, True, "1", math.inf, math.nan])
def test_invalid_charge_is_rejected_without_changing_budget(value):
    budget = LlmBudget()
    with pytest.raises(ValueError):
        budget.charge(value)
    assert budget.remaining_seconds() == 30
