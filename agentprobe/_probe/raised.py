"""The exception each injected fault raises, fresh for every call."""

from __future__ import annotations

import types
from collections.abc import Callable
from typing import Any

from agentprobe._probe.tools import _label
from agentprobe.errors import ProbeError
from agentprobe.faults import (
    ToolCallAPIError,
    ToolCallError,
    ToolCallMalformedOutput,
    ToolCallRateLimited,
    ToolCallTimeout,
)

_FAULTS: dict[str, Callable[[], ToolCallError]] = {
    "timeout": lambda: ToolCallTimeout("Tool call timed out (injected by AgentProbe)"),
    "rate_limit": lambda: ToolCallRateLimited(retry_after=1.0),
    "api_error": lambda: ToolCallAPIError(status_code=503),
    "malformed_output": lambda: ToolCallMalformedOutput(
        "Tool returned unparseable output (injected by AgentProbe)"
    ),
}


_MISSING = object()


def _field_names(cls: type) -> list[str]:
    """Attributes stored outside the instance dict: ``__slots__`` entries and the
    fields built-in exceptions keep in C (``OSError.filename``,
    ``UnicodeError.encoding``, ``ImportError.name``, ...)."""
    names: dict[str, None] = {}
    for klass in cls.__mro__:
        for name, attr in vars(klass).items():
            if name.startswith("__") or name in {"args"}:
                continue
            if isinstance(attr, (types.MemberDescriptorType, types.GetSetDescriptorType)):
                names[name] = None
    return list(names)


def _same(a: Any, b: Any) -> bool:
    if a is b:
        return True
    try:
        return bool(type(a) is type(b) and a == b)
    except Exception:  # noqa: BLE001 - values that can't be compared don't match
        return False


def _message(exc: BaseException) -> str | None:
    try:
        return str(exc)
    except Exception:  # noqa: BLE001 - __str__ of arbitrary user exceptions
        return None


def _clone_exception(exc: BaseException) -> BaseException:
    """A fresh copy of *exc* for each injection, or ``ProbeError`` if one can't be made.

    ``copy.copy`` rebuilds an exception by calling ``type(exc)(*exc.args)``, which
    re-runs ``__init__``: a message an ``__init__`` already formatted is formatted
    again, and an ``__init__`` with other parameters raises ``TypeError``. This
    creates the instance without ``__init__`` and copies its arguments, instance
    dict, ``__slots__`` and built-in exception fields (shallowly), plus
    ``__cause__``. The copy is then compared with the original field by field;
    anything that differs is reported instead of injecting a different exception.
    A fresh copy keeps tracebacks from one injection out of the next.
    """
    cls = type(exc)
    hint = "pass the exception class or a fault name instead, or a simpler instance"
    try:
        new = cls.__new__(cls, *exc.args)
    except Exception as err:  # noqa: BLE001
        raise ProbeError(
            f"cannot copy the exception {_label(exc)} for injection ({type(err).__name__}); {hint}"
        ) from None
    new.args = exc.args
    state = getattr(exc, "__dict__", None)
    if state:
        new.__dict__.update(state)
    fields = _field_names(cls)
    for name in fields:
        value = getattr(exc, name, _MISSING)
        if value is _MISSING or _same(getattr(new, name, _MISSING), value):
            continue
        try:
            setattr(new, name, value)
        except (AttributeError, TypeError):
            pass  # read-only; the check below reports it if it differs
    new.__cause__ = exc.__cause__
    new.__suppress_context__ = exc.__suppress_context__
    if _message(new) != _message(exc):
        # A C-level field can be unset or explicitly None and read back as None
        # either way, yet change the message: on Windows, OSError(2, "x", "a",
        # None, "b") stores winerror=None and prints "[WinError None] ...". Set
        # every field explicitly and let the comparison below decide.
        for name in fields:
            value = getattr(exc, name, _MISSING)
            if value is not _MISSING:
                try:
                    setattr(new, name, value)
                except (AttributeError, TypeError):
                    pass

    differs = [
        name
        for name in fields
        if not _same(getattr(new, name, _MISSING), getattr(exc, name, _MISSING))
    ]
    if not _same(new.args, exc.args):
        differs.append("args")
    if not _same(getattr(new, "__dict__", None), state):
        differs.append("__dict__")
    try:
        if str(new) != str(exc):
            differs.append("message")
    except Exception:  # noqa: BLE001
        differs.append("message")
    if differs:
        raise ProbeError(
            f"cannot copy the exception {_label(exc)} exactly for injection "
            f"(would differ in: {', '.join(differs)}); {hint}"
        )
    return new


def _fault_factory(
    with_: str | type[BaseException] | BaseException,
) -> Callable[[], BaseException]:
    if isinstance(with_, str):
        try:
            return _FAULTS[with_]
        except KeyError:
            raise ProbeError(
                f"Unknown fault {with_!r}; use one of {sorted(_FAULTS)} or an exception"
            ) from None
    if isinstance(with_, BaseException):
        _clone_exception(with_)  # fail at declaration, not mid-run, if it can't be copied
        return lambda: _clone_exception(with_)
    if isinstance(with_, type) and issubclass(with_, BaseException):
        return lambda: with_(f"{with_.__name__} injected by AgentProbe")
    raise ProbeError(f"with_ must be a fault name, an exception class or instance, not {with_!r}")


def _fault_label(with_: Any) -> str:
    if isinstance(with_, str):
        return with_
    if isinstance(with_, BaseException):
        return type(with_).__name__
    return getattr(with_, "__name__", repr(with_))
