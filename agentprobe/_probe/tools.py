"""What a tool is: its name, its identity and its kind."""

from __future__ import annotations

import functools
import inspect
import types
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from agentprobe.errors import ProbeError

#: Set on every tool AgentProbe has wrapped or instrumented (its key), so the
#: framework-level interceptor never wraps a tool twice.
_WRAPPED_MARK = "__agentprobe_key__"


def _artifact_adapter(tool: Any) -> Callable[[Any], Any] | None:
    """A tool with ``response_format="content_and_artifact"`` must return a
    ``(content, artifact)`` pair. A substituted value that isn't one is delivered as
    ``(value, None)``, instead of failing inside LangChain."""
    if getattr(tool, "response_format", "content") != "content_and_artifact":
        return None

    def adapt(value: Any) -> Any:
        return value if isinstance(value, tuple) and len(value) == 2 else (value, None)

    return adapt


def _is_langchain_tool(tool: Any) -> bool:
    try:
        from langchain_core.tools import BaseTool
    except ImportError:  # pragma: no cover
        return False
    return isinstance(tool, BaseTool)


@dataclass(frozen=True, eq=False)
class _MethodIdentity:
    """A bound method, which is a new object on every attribute access: the same
    method when its owner is the same object and its function is the same."""

    owner: Any
    func: Any  # Python methods: the function object; built-ins: the method name

    def same_as(self, other: _MethodIdentity) -> bool:
        if self.owner is not other.owner:
            return False
        if isinstance(self.func, str) or isinstance(other.func, str):
            return bool(self.func == other.func)
        return self.func is other.func


_BUILTIN_METHOD_TYPES = (types.BuiltinMethodType, types.MethodWrapperType)


def _identity(tool: Any) -> Any:
    """What makes two wrapped tools "the same tool"."""
    if inspect.ismethod(tool):
        return _MethodIdentity(tool.__self__, tool.__func__)
    if isinstance(tool, _BUILTIN_METHOD_TYPES):
        # ``items.append`` or ``(1).__add__``: no ``__func__``, so the method is
        # identified by its name on its owner (for a plain built-in function such
        # as ``len``, the owner is its module).
        return _MethodIdentity(getattr(tool, "__self__", None), tool.__name__)
    return tool


def _same_identity(a: Any, b: Any) -> bool:
    if isinstance(a, _MethodIdentity) and isinstance(b, _MethodIdentity):
        return a.same_as(b)
    return a is b


def _label(obj: Any) -> str:
    """Names an object for an error message without its repr, which can carry values
    (a functools.partial's bound arguments, an exception's message)."""
    if isinstance(obj, functools.partial):
        return f"functools.partial of {_label(obj.func)}"
    name = getattr(obj, "__qualname__", None) or getattr(obj, "__name__", None)
    kind = type(obj).__qualname__
    return f"{kind} {name!r}" if isinstance(name, str) and name else f"a {kind} object"


def _tool_name(tool: Any) -> str:
    if isinstance(tool, str):
        return tool
    name = getattr(tool, "name", None) or getattr(tool, "__name__", None)
    if not name:
        raise ProbeError(f"cannot determine the tool name of {_label(tool)}")
    return str(name)


def _public_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Drop framework plumbing (callbacks, run managers, config) from the log."""
    return {k: v for k, v in kwargs.items() if k not in {"run_manager", "callbacks", "config"}}
