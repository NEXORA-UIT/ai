"""Synchronous facade over cancellable request-local LLM attempts with failover."""

import asyncio
import logging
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

logger = logging.getLogger("uvicorn.error")


class RequestLlmSession:
    def __init__(
        self,
        factory: ProviderFactory | None,
        *,
        budget: LlmBudget,
        fallback_factory: ProviderFactory | None = None,
        primary_target: tuple[str, str] | None = None,
        fallback_target: tuple[str, str] | None = None,
    ) -> None:
        if factory is not None and not isinstance(factory, ProviderFactory):
            raise TypeError("Expected one provider factory or None")
        if fallback_factory is not None and not isinstance(
            fallback_factory, ProviderFactory
        ):
            raise TypeError("Expected one fallback provider factory or None")
        self._factory = factory
        self._fallback_factory = fallback_factory
        self._primary_target = primary_target
        self._fallback_target = fallback_target
        self._provider: AsyncLlmProvider | None = None
        self._fallback_provider: AsyncLlmProvider | None = None
        self._pinned_fallback = False
        self._last_target: tuple[str, str] | None = primary_target
        self._budget = budget
        self._failed = False
        self._gate = Lock()
        self._runner: asyncio.Runner | None = None

    def _run_coro(self, coro):
        if self._runner is None:
            self._runner = asyncio.Runner()
            self._runner.__enter__()
        return self._runner.run(coro)

    def close(self) -> None:
        """Close both provider transports before closing the session event loop."""
        runner = self._runner
        self._runner = None
        try:
            if runner is not None:
                runner.run(self._close_providers_safely())
        finally:
            self._provider = None
            self._fallback_provider = None
            if runner is not None:
                runner.close()

    def __enter__(self) -> "RequestLlmSession":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self) -> None:
        runner = getattr(self, "_runner", None)
        if runner is None:
            return
        self._runner = None
        for name in ("_provider", "_fallback_provider"):
            close = getattr(getattr(self, name, None), "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            try:
                runner.close()
            except Exception:
                pass

    @property
    def active_target(self) -> tuple[str, str] | None:
        """Return (provider, model) that served the most recent successful call."""
        return self._last_target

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

    def _selected_fallback_provider(self) -> AsyncLlmProvider | None:
        if self._fallback_factory is None:
            return None
        if self._fallback_provider is None:
            try:
                provider = self._fallback_factory.create()
            except Exception as exc:
                logger.warning(
                    "Failed to initialize fallback LLM provider (%s)",
                    type(exc).__name__,
                )
                return None
            if not callable(getattr(provider, "generate", None)):
                logger.warning("Fallback LLM provider does not expose generate()")
                return None
            self._fallback_provider = provider
        return self._fallback_provider

    @staticmethod
    def _is_fallback_eligible(exc: BaseException) -> bool:
        if isinstance(exc, (LlmBudgetExceeded, LlmCancelledError)):
            return False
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
            if self._pinned_fallback:
                fallback = self._selected_fallback_provider()
                if fallback is not None:
                    reply = await self._complete_with_provider(
                        fallback, request, allowance=allowance, started=started
                    )
                    if self._fallback_target is not None:
                        self._last_target = self._fallback_target
                    return reply
            provider = self._selected_provider()
            try:
                reply = await self._complete_with_provider(
                    provider, request, allowance=allowance, started=started
                )
                if self._primary_target is not None:
                    self._last_target = self._primary_target
                return reply
            except BaseException as primary_exc:
                fallback = (
                    self._selected_fallback_provider()
                    if self._is_fallback_eligible(primary_exc)
                    else None
                )
                if fallback is None:
                    raise
                reply = await self._complete_with_provider(
                    fallback, request, allowance=allowance, started=started
                )
                self._pinned_fallback = True
                if self._fallback_target is not None:
                    self._last_target = self._fallback_target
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
            if self._pinned_fallback:
                fallback = self._selected_fallback_provider()
                if fallback is not None:
                    reply = await self._stream_with_provider(
                        fallback,
                        request,
                        allowance=allowance,
                        started=started,
                        on_delta=on_delta,
                        cancel_event=cancel_event,
                    )
                    if self._fallback_target is not None:
                        self._last_target = self._fallback_target
                    return reply
            provider = self._selected_provider()
            try:
                reply = await self._stream_with_provider(
                    provider,
                    request,
                    allowance=allowance,
                    started=started,
                    on_delta=wrapped_delta,
                    cancel_event=cancel_event,
                )
                if self._primary_target is not None:
                    self._last_target = self._primary_target
                return reply
            except BaseException as primary_exc:
                if cancel_event is not None and cancel_event.is_set():
                    raise LlmCancelledError() from None
                fallback = (
                    self._selected_fallback_provider()
                    if not emitted_delta and self._is_fallback_eligible(primary_exc)
                    else None
                )
                if fallback is None:
                    raise
                reply = await self._stream_with_provider(
                    fallback,
                    request,
                    allowance=allowance,
                    started=started,
                    on_delta=on_delta,
                    cancel_event=cancel_event,
                )
                self._pinned_fallback = True
                if self._fallback_target is not None:
                    self._last_target = self._fallback_target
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

    async def _close_providers_safely(self) -> None:
        providers = (self._provider, self._fallback_provider)
        for index, provider in enumerate(providers):
            if provider is None or (index == 1 and provider is providers[0]):
                continue
            try:
                aclose = getattr(provider, "aclose", None)
                close = getattr(provider, "close", None)
                if callable(aclose):
                    await aclose()
                elif callable(close):
                    close()
            except Exception:
                logger.debug("LLM provider cleanup failed", exc_info=True)
