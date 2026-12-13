"""Synchronous facade over cancellable, forward-only request-local attempts."""

import asyncio
from collections.abc import Sequence
from threading import Lock

from src.agent.runner import ModelIncompleteError, ModelReply
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    PROVIDER_ORDER,
    AsyncLlmProvider,
    LlmBudgetExceeded,
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
    LlmUnavailableError,
    ProviderFactory,
)


class RequestLlmSession:
    def __init__(
        self, factories: Sequence[ProviderFactory], *, budget: LlmBudget
    ) -> None:
        names = [factory.name for factory in factories]
        if len(names) != len(set(names)):
            raise ValueError("A provider may appear only once per session")
        self._factories = tuple(
            sorted(factories, key=lambda factory: PROVIDER_ORDER.index(factory.name))
        )
        self._budget = budget
        self._cursor = 0
        self._provider: AsyncLlmProvider | None = None
        self._failed = False
        self._gate = Lock()

    def complete(self, request: LlmRequest) -> ModelReply:
        if not isinstance(request, LlmRequest):
            raise TypeError("Expected an LlmRequest")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Run synchronous LLM completion outside the event loop")
        if not self._gate.acquire(blocking=False):
            raise RuntimeError("An LLM session cannot process concurrent calls")
        try:
            if self._budget.remaining_seconds() <= 0:
                raise LlmBudgetExceeded()
            if self._failed:
                raise LlmUnavailableError()
            if not self._factories:
                raise LlmConfigurationError("missing_credentials")
            return asyncio.run(self._complete(request))
        except BaseException:
            self._failed = True
            raise
        finally:
            self._gate.release()

    def _selected_provider(self) -> AsyncLlmProvider:
        if self._provider is None:
            try:
                provider = self._factories[self._cursor].create()
            except LlmConfigurationError:
                raise
            except Exception:
                raise LlmConfigurationError("invalid_provider_config") from None
            if not callable(getattr(provider, "generate", None)):
                raise LlmConfigurationError("invalid_provider_config")
            self._provider = provider
        return self._provider

    async def _complete(self, request: LlmRequest) -> ModelReply:
        while self._cursor < len(self._factories):
            allowance = self._budget.remaining_seconds()
            if allowance <= 0:
                raise LlmBudgetExceeded()
            started = self._budget.clock()
            try:
                provider = self._selected_provider()
                remaining = allowance - (self._budget.clock() - started)
                if remaining <= 0:
                    raise LlmBudgetExceeded()
                deadline = asyncio.timeout(remaining)
                try:
                    async with deadline:
                        reply = await provider.generate(
                            request, timeout_seconds=remaining
                        )
                except TimeoutError:
                    if deadline.expired():
                        raise LlmBudgetExceeded() from None
                    raise TimeoutError("LLM provider timed out") from None
                if deadline.expired() or self._budget.clock() - started >= allowance:
                    raise LlmBudgetExceeded()
                if not isinstance(reply, ModelReply):
                    raise LlmProtocolError()
                return reply
            except LlmHttpError as exc:
                if self._budget.clock() - started >= allowance:
                    raise LlmBudgetExceeded() from None
                if not exc.retryable:
                    raise
                self._cursor += 1
                self._provider = None
            except (
                LlmBudgetExceeded,
                LlmConfigurationError,
                LlmProtocolError,
                LlmTransportError,
                LlmUnavailableError,
            ):
                raise
            except TimeoutError:
                raise TimeoutError("LLM provider timed out") from None
            except ModelIncompleteError:
                raise ModelIncompleteError("provider_incomplete") from None
            except Exception:
                raise LlmUnavailableError() from None
            finally:
                self._budget.charge(max(0.0, self._budget.clock() - started))
        raise LlmUnavailableError()
