"""Arize Phoenix OpenTelemetry integration for RAG Query Preprocessing and downstream stages."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from typing import Any, Callable, Iterator, Literal, TypeVar

import wrapt
from openinference.instrumentation import OITracer, TraceConfig, using_session
from opentelemetry import trace
from phoenix.otel import register

logger = logging.getLogger(__name__)

_F = TypeVar("_F", bound=Callable[..., Any])
_LOCK = threading.Lock()
_TRACER_PROVIDER: Any = None


def _has_active_global_provider() -> bool:
    """Return True when a non-noop OpenTelemetry TracerProvider is globally registered."""
    try:
        provider = trace.get_tracer_provider()
        return type(provider).__name__ not in (
            "ProxyTracerProvider",
            "DefaultTracerProvider",
            "NoOpTracerProvider",
        )
    except Exception:
        return False


def is_tracing_active() -> bool:
    """Return True if Phoenix or a non-noop OTel TracerProvider is active."""
    return _TRACER_PROVIDER is not None or _has_active_global_provider()


def init_phoenix_tracing(
    *,
    project_name: str = "Rag_eval",
    endpoint: str | None = None,
    batch: bool = False,
    protocol: Literal["http/protobuf", "grpc"] | None = None,
    api_key: str | None = None,
    verbose: bool = False,
    enabled: bool = True,
    force: bool = False,
) -> Any:
    """Register the Phoenix OpenTelemetry TracerProvider once (fail-open & idempotent)."""
    global _TRACER_PROVIDER

    if not enabled:
        return None

    with _LOCK:
        if _TRACER_PROVIDER is not None and not force:
            return _TRACER_PROVIDER

        try:
            kwargs: dict[str, Any] = {
                "project_name": project_name,
                "batch": batch,
                "set_global_tracer_provider": True,
                "verbose": verbose,
                "auto_instrument": False,
            }
            if endpoint and endpoint.strip():
                kwargs["endpoint"] = endpoint.strip()
            if protocol:
                kwargs["protocol"] = protocol
            if api_key and api_key.strip():
                kwargs["api_key"] = api_key.strip()

            _TRACER_PROVIDER = register(**kwargs)
            return _TRACER_PROVIDER
        except Exception as exc:
            logger.warning("Phoenix tracing initialization failed (continuing untraced): %s", exc)
            return None


def get_phoenix_tracer(name: str = __name__) -> OITracer:
    """Return an OpenInference tracer backed by the registered Phoenix or active OTel provider."""
    if _TRACER_PROVIDER is not None:
        return _TRACER_PROVIDER.get_tracer(name)
    return OITracer(trace.get_tracer(name), config=TraceConfig())


def shutdown_phoenix_tracing(timeout_millis: int = 5000) -> None:
    """Flush buffered spans and shut down the registered Phoenix TracerProvider (fail-open)."""
    global _TRACER_PROVIDER

    with _LOCK:
        provider = _TRACER_PROVIDER
        _TRACER_PROVIDER = None

    if provider is None:
        return

    try:
        if hasattr(provider, "force_flush"):
            provider.force_flush(timeout_millis=timeout_millis)
        if hasattr(provider, "shutdown"):
            provider.shutdown()
    except Exception as exc:
        logger.warning("Phoenix tracing shutdown warning: %s", exc)


def reset_phoenix_tracing() -> None:
    """Clear module-level tracer state (intended for unit tests)."""
    global _TRACER_PROVIDER
    with _LOCK:
        _TRACER_PROVIDER = None


@contextlib.contextmanager
def phoenix_session_context(session_id: str | None) -> Iterator[None]:
    """Propagate OpenInference session.id to child OITracer spans when tracing is active."""
    clean_id = (session_id or "").strip()
    if not clean_id or not is_tracing_active():
        yield
        return

    with using_session(clean_id):
        yield


def set_span_session_id(session_id: str | None) -> None:
    """Attach session.id directly onto the currently active OTel span."""
    clean_id = (session_id or "").strip()
    if not clean_id:
        return
    try:
        span = trace.get_current_span()
        if span and span.get_span_context().is_valid:
            span.set_attribute("session.id", clean_id)
    except Exception:
        pass


def trace_chain(name: str | None = None) -> Callable[[_F], _F]:
    """Decorate a sync or async function/method as an OpenInference CHAIN span lazily."""

    def decorator(func: _F) -> _F:
        span_name = name or func.__qualname__
        module_name = func.__module__

        @wrapt.decorator
        def sync_wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            if not is_tracing_active():
                return wrapped(*args, **kwargs)
            tracer = get_phoenix_tracer(module_name)
            return tracer.chain(wrapped, name=span_name)(*args, **kwargs)

        @wrapt.decorator
        async def async_wrapper(
            wrapped: Callable[..., Any],
            instance: Any,
            args: tuple[Any, ...],
            kwargs: dict[str, Any],
        ) -> Any:
            if not is_tracing_active():
                return await wrapped(*args, **kwargs)
            tracer = get_phoenix_tracer(module_name)
            return await tracer.chain(wrapped, name=span_name)(*args, **kwargs)

        if asyncio.iscoroutinefunction(func):
            return async_wrapper(func)  # type: ignore[return-value]
        return sync_wrapper(func)  # type: ignore[return-value]

    return decorator
