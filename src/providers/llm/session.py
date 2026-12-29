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
    def __init__(
        self,
        factory: ProviderFactory | None,
        *,
        budget: LlmBudget,
        fallback_factory: ProviderFactory | None = None,
    ) -> None:
        if factory is not None and not isinstance(factory, ProviderFactory):
            raise TypeError("Expected one provider factory or None")
        if fallback_factory is not None and not isinstance(
            fallback_factory, ProviderFactory
        ):
            raise TypeError("Expected one fallback provider factory or None")
        self._factory = factory
        self._fallback_factory = fallback_factory
        self._budget = budget
        self._provider: AsyncLlmProvider | None = None
        self._fallback_provider: AsyncLlmProvider | None = None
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
            if self._factory is None:
                raise LlmConfigurationError("missing_credentials")
            return asyncio.run(self._complete(request))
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
            return asyncio.run(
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

    def _selected_fallback_provider(self) -> AsyncLlmProvider | None:
        if self._fallback_factory is None:
            return None
        if self._fallback_provider is None:
            try:
                provider = self._fallback_factory.create()
            except Exception:
                return None
            if not callable(getattr(provider, "generate", None)):
                return None
            self._fallback_provider = provider
        return self._fallback_provider

    @staticmethod
    def _is_fallback_eligible(exc: BaseException) -> bool:
        if isinstance(exc, LlmHttpError):
            return exc.status_code == 429 or 500 <= exc.status_code <= 599
        return isinstance(exc, (LlmTransportError, TimeoutError))

    async def _complete_with_provider(
        self,
        provider: AsyncLlmProvider,
        request: LlmRequest,
        *,
        allowance: float,
        started: float,
    ) -> ModelReply:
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

    async def _complete(self, request: LlmRequest) -> ModelReply:
        allowance = self._budget.remaining_seconds()
        if allowance <= 0:
            raise LlmBudgetExceeded()
        started = self._budget.clock()
        try:
            provider = self._selected_provider()
            try:
                return await self._complete_with_provider(
                    provider, request, allowance=allowance, started=started
                )
            except BaseException as primary_exc:
                fallback = (
                    self._selected_fallback_provider()
                    if self._is_fallback_eligible(primary_exc)
                    else None
                )
                if fallback is None:
                    raise
                return await self._complete_with_provider(
                    fallback, request, allowance=allowance, started=started
                )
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

    async def _stream_with_provider(
        self,
        provider: AsyncLlmProvider,
        request: LlmRequest,
        *,
        allowance: float,
        started: float,
        on_delta: Callable[[str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> ModelReply:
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
        emitted_delta = False

        def _tracked_on_delta(chunk: str) -> None:
            nonlocal emitted_delta
            if chunk:
                emitted_delta = True
            if on_delta is not None:
                on_delta(chunk)

        wrapped_delta = _tracked_on_delta if on_delta is not None else None
        try:
            provider = self._selected_provider()
            try:
                return await self._stream_with_provider(
                    provider,
                    request,
                    allowance=allowance,
                    started=started,
                    on_delta=wrapped_delta,
                    cancel_event=cancel_event,
                )
            except BaseException as primary_exc:
                fallback = (
                    self._selected_fallback_provider()
                    if not emitted_delta and self._is_fallback_eligible(primary_exc)
                    else None
                )
                if fallback is None:
                    raise
                return await self._stream_with_provider(
                    fallback,
                    request,
                    allowance=allowance,
                    started=started,
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                )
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
