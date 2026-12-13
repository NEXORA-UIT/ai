"""Accumulate active model time without charging gaps spent running tools."""

import math
from collections.abc import Callable
from time import monotonic


def _seconds(value: float, *, positive: bool) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or (positive and value == 0)
    ):
        raise ValueError(
            "Seconds must be finite and nonnegative; limit must be positive"
        )
    return float(value)


class LlmBudget:
    def __init__(
        self, max_seconds: float = 30.0, *, clock: Callable[[], float] = monotonic
    ) -> None:
        self._limit = _seconds(max_seconds, positive=True)
        self._spent = 0.0
        self.clock = clock

    def remaining_seconds(self) -> float:
        return max(0.0, self._limit - self._spent)

    def charge(self, elapsed_seconds: float) -> None:
        elapsed = _seconds(elapsed_seconds, positive=False)
        self._spent = min(self._limit, self._spent + elapsed)
