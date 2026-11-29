"""OpenTelemetry, when it is installed.

``agentprobe.testing`` emits a span per tool call. OpenTelemetry is optional
(the ``observability`` extra): when ``opentelemetry-api`` is importable, spans go
to whatever tracer provider the application configured, exactly as before;
without it, a no-op tracer stands in and recorded span ids are all zeros, the
same value OpenTelemetry reports when no SDK is configured.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class _NoopSpanContext:
    span_id = 0
    trace_id = 0


class _NoopSpan:
    def get_span_context(self) -> _NoopSpanContext:
        return _NoopSpanContext()

    def set_attribute(self, key: str, value: Any) -> None:
        pass

    def set_status(self, *args: Any, **kwargs: Any) -> None:
        pass

    def record_exception(self, *args: Any, **kwargs: Any) -> None:
        pass

    def add_event(self, *args: Any, **kwargs: Any) -> None:
        pass


class _NoopTracer:
    @contextmanager
    def start_as_current_span(self, name: str, **kwargs: Any) -> Iterator[_NoopSpan]:
        yield _NoopSpan()


def get_tracer(name: str) -> Any:
    """An OpenTelemetry tracer if OpenTelemetry is installed, otherwise a no-op one."""
    try:
        from opentelemetry import trace
    except ImportError:
        return _NoopTracer()
    return trace.get_tracer(name)


def record_error(span: Any, exc: BaseException, message: str) -> None:
    """Record *exc* on *span* the way OpenTelemetry does when a span exits with an
    exception, but never raise: OpenTelemetry calls ``str(exc)``, and an exception
    whose ``__str__`` fails would otherwise replace the tool's own exception.
    *message* is the exception text, already computed safely."""
    try:
        span.record_exception(exc)
    except Exception:  # noqa: BLE001 - telemetry must not change what the agent sees
        try:
            span.add_event(
                "exception",
                {"exception.type": type(exc).__qualname__, "exception.message": message},
            )
        except Exception:  # noqa: BLE001
            pass
    try:
        from opentelemetry.trace import Status, StatusCode
    except ImportError:
        return
    try:
        span.set_status(Status(StatusCode.ERROR, f"{type(exc).__name__}: {message}"))
    except Exception:  # noqa: BLE001
        pass
