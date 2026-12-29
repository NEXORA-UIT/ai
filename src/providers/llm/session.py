"""Gemini-only synchronous facade over cancellable request-local attempts."""

import asyncio
import threading
from collections.abc import Callable
from threading import Lock

from src.agent.runner import ModelIncompleteError, ModelReply
from src.providers.llm.budget import LlmBudget
from src.providers.llm.contracts import (
    AsyncLlmProvider,
    LlmBudgetExceeded,
    LlmCancelledError,
    LlmConfigurationError,
    LlmHttpError,
    LlmProtocolError,
    LlmRequest,
    LlmTransportError,
    LlmUnavailableError,
    ProviderFactory,
)


class RequestLlmSession:
    def __init__(self, factory: ProviderFactory | None, *, budget: LlmBudget) -> None:
        if factory is not None and not isinstance(factory, ProviderFactory):
            raise TypeError("Expected one Gemini factory or None")
        self._factory = factory
        self._budget = budget
        self._provider: AsyncLlmProvider | None = None
        self._failed = False
        self._gate = Lock()
        self._runner: asyncio.Runner | None = None

    def _run_coro(self, coro):
        if self._runner is None:
            self._runner = asyncio.Runner()
            self._runner.__enter__()
        return self._runner.run(coro)

    def close(self) -> None:
        """Close any cached provider transports and the session event loop."""
        runner = self._runner
        provider = self._provider
        self._runner = None
        try:
            if provider is not None:
                aclose_fn = getattr(provider, "aclose", None)
                close_fn = getattr(provider, "close", None)
                if callable(aclose_fn) and runner is not None:
                    coro = aclose_fn()
                    try:
                        runner.run(coro)
                    except Exception:
                        coro.close()
                        if callable(close_fn):
                            close_fn()
                elif callable(close_fn):
                    close_fn()
        finally:
            if runner is not None:
                runner.close()

    def __enter__(self) -> "RequestLlmSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        runner = getattr(self, "_runner", None)
        provider = getattr(self, "_provider", None)
        self._runner = None
        if provider is not None:
            close_fn = getattr(provider, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
        if runner is not None:
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                try:
                    runner.close()
                except Exception:
                    pass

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
            if self._factory is None:
                raise LlmConfigurationError("missing_credentials")
            return self._run_coro(self._complete(request))
        except BaseException:
            self._failed = True
            raise
        finally:
            self._gate.release()

    def complete_stream(
        self,
        request: LlmRequest,
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelReply:
        if not isinstance(request, LlmRequest):
            raise TypeError("Expected an LlmRequest")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError("Run synchronous LLM completion outside the event loop")
        if cancel_event is not None and cancel_event.is_set():
            raise LlmCancelledError()
        if not self._gate.acquire(blocking=False):
            raise RuntimeError("An LLM session cannot process concurrent calls")
        try:
            if self._budget.remaining_seconds() <= 0:
                raise LlmBudgetExceeded()
            if self._failed:
                raise LlmUnavailableError()
            if self._factory is None:
                raise LlmConfigurationError("missing_credentials")
            return self._run_coro(
                self._complete_stream(
                    request, on_delta=on_delta, cancel_event=cancel_event
                )
            )
        except BaseException:
            self._failed = True
            raise
        finally:
            self._gate.release()

    def _selected_provider(self) -> AsyncLlmProvider:
        if self._provider is None:
            try:
                assert self._factory is not None
                provider = self._factory.create()
            except LlmConfigurationError:
                raise
            except Exception:
                raise LlmConfigurationError("invalid_provider_config") from None
            if not callable(getattr(provider, "generate", None)):
                raise LlmConfigurationError("invalid_provider_config")
            self._provider = provider
        return self._provider

    async def _complete(self, request: LlmRequest) -> ModelReply:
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
                    reply = await provider.generate(request, timeout_seconds=remaining)
            except TimeoutError:
                if deadline.expired():
                    raise LlmBudgetExceeded() from None
                raise TimeoutError("LLM provider timed out") from None
            if deadline.expired() or self._budget.clock() - started >= allowance:
                raise LlmBudgetExceeded()
            if not isinstance(reply, ModelReply):
                raise LlmProtocolError()
            return reply
        except LlmHttpError:
            if self._budget.clock() - started >= allowance:
                raise LlmBudgetExceeded() from None
            raise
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

    async def _complete_stream(
        self,
        request: LlmRequest,
        *,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelReply:
        allowance = self._budget.remaining_seconds()
        if allowance <= 0:
            raise LlmBudgetExceeded()
        started = self._budget.clock()
        try:
            provider = self._selected_provider()
            remaining = allowance - (self._budget.clock() - started)
            if remaining <= 0:
                raise LlmBudgetExceeded()
            stream_fn = getattr(provider, "generate_stream", None)

            async def _invoke() -> ModelReply:
                if callable(stream_fn):
                    return await stream_fn(
                        request, timeout_seconds=remaining, on_delta=on_delta
                    )
                reply = await provider.generate(request, timeout_seconds=remaining)
                if on_delta is not None and reply.text and not reply.tool_calls:
                    on_delta(reply.text)
                return reply

            deadline = asyncio.timeout(remaining)
            try:
                async with deadline:
                    if cancel_event is None:
                        reply = await _invoke()
                    else:
                        work_task = asyncio.create_task(_invoke())

                        async def _watch_cancel() -> None:
                            while not cancel_event.is_set():
                                await asyncio.sleep(0.05)
                            work_task.cancel()

                        watcher = asyncio.create_task(_watch_cancel())
                        try:
                            reply = await work_task
                        except asyncio.CancelledError:
                            if cancel_event.is_set():
                                raise LlmCancelledError() from None
                            raise
                        finally:
                            watcher.cancel()
                            try:
                                await watcher
                            except asyncio.CancelledError:
                                pass
            except TimeoutError:
                if deadline.expired():
                    raise LlmBudgetExceeded() from None
                raise TimeoutError("LLM provider timed out") from None
            if cancel_event is not None and cancel_event.is_set():
                raise LlmCancelledError()
            if deadline.expired() or self._budget.clock() - started >= allowance:
                raise LlmBudgetExceeded()
            if not isinstance(reply, ModelReply):
                raise LlmProtocolError()
            return reply
        except LlmHttpError:
            if self._budget.clock() - started >= allowance:
                raise LlmBudgetExceeded() from None
            raise
        except (
            LlmBudgetExceeded,
            LlmCancelledError,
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
