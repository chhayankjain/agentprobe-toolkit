"""The stable public API can't change shape by accident.

``tests/api_snapshot.txt`` records the structure of the stable modules (see
``docs/stability.md``): every exported name, base classes, each public function's
and method's parameters (names, order, kind and defaults) and whether it is async,
properties, and the public fields of results and records. This test fails when any
of these differ. It doesn't check types, return values or behaviour, so it is a
guard against accidental changes, not a complete compatibility check.

If a change is intended, regenerate the file and commit it with the change:

    python tests/test_api_snapshot.py --update

A removed or renamed name, or a changed parameter, is a breaking change: it needs a
deprecation first (``docs/stability.md``). Additions are fine in a minor release.
"""

from __future__ import annotations

import dataclasses
import enum
import importlib
import inspect
import sys
from pathlib import Path
from typing import Any

SNAPSHOT = Path(__file__).with_name("api_snapshot.txt")

# Modules covered by the stability promise. Their ``__all__`` is the public API.
STABLE_MODULES = (
    "agentprobe.testing",
    "agentprobe.faults",
    "agentprobe.script",
    "agentprobe.errors",
    "agentprobe.sweep",
)


def _default(value: Any) -> str:
    if isinstance(value, enum.Enum):
        return f"{type(value).__name__}.{value.name}"
    return repr(value)


def _signature(obj: Any) -> str:
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(?)"
    parts: list[str] = []
    seen_kw_only = False
    params = list(sig.parameters.values())
    for i, param in enumerate(params):
        kind = param.kind
        if i and params[i - 1].kind is param.POSITIONAL_ONLY and kind is not param.POSITIONAL_ONLY:
            parts.append("/")
        if kind is param.VAR_POSITIONAL:
            seen_kw_only = True
            parts.append(f"*{param.name}")
            continue
        if kind is param.VAR_KEYWORD:
            parts.append(f"**{param.name}")
            continue
        if kind is param.KEYWORD_ONLY and not seen_kw_only:
            seen_kw_only = True
            parts.append("*")
        text = param.name
        if param.default is not param.empty:
            text += f"={_default(param.default)}"
        parts.append(text)
    if params and params[-1].kind is params[-1].POSITIONAL_ONLY:
        parts.append("/")
    return "(" + ", ".join(parts) + ")"


# Classes AgentProbe builds for you (with probe(), p.on(), p.model() or a run).
# Their constructors are internal; their public attributes and methods are the API.
_BUILT_FOR_YOU = {"ToolScenarios", "ScriptedModel"}


def _def(obj: Any) -> str:
    """``async def`` for coroutine and async-generator functions, else ``def``.

    Checks the callable as exposed, without following ``__wrapped__``: a sync
    function decorated with ``functools.wraps(async_original)`` is sync.
    """
    if inspect.iscoroutinefunction(obj) or inspect.isasyncgenfunction(obj):
        return "async def"
    return "def"


def _members(cls: type) -> list[str]:
    lines: list[str] = []
    skip_init = dataclasses.is_dataclass(cls) or cls.__name__ in _BUILT_FOR_YOU
    if dataclasses.is_dataclass(cls):
        names = [f.name for f in dataclasses.fields(cls) if not f.name.startswith("_")]
        lines.append(f"    fields: {', '.join(names)}")
    for name in sorted(vars(cls)):
        if name == "__init__" and skip_init:
            continue
        if name.startswith("_") and name != "__init__":
            continue
        raw = inspect.getattr_static(cls, name)
        if isinstance(raw, property):
            lines.append(f"    {name}: property")
        elif isinstance(raw, (staticmethod, classmethod)):
            kind = "staticmethod" if isinstance(raw, staticmethod) else "classmethod"
            func = raw.__func__
            lines.append(f"    {kind} {_def(func)} {name}{_signature(getattr(cls, name))}")
        elif inspect.isfunction(raw):
            lines.append(f"    {_def(raw)} {name}{_signature(raw)}")
        elif isinstance(raw, enum.Enum):
            lines.append(f"    {name} = {raw.value!r}")
    return lines


def current_api() -> str:
    lines: list[str] = []
    for module_name in STABLE_MODULES:
        module = importlib.import_module(module_name)
        lines.append(f"[{module_name}]")
        for name in sorted(module.__all__):
            obj = getattr(module, name)
            if inspect.ismodule(obj):
                lines.append(f"{name}: module {obj.__name__}")
            elif inspect.isclass(obj):
                bases = ", ".join(b.__name__ for b in obj.__bases__)
                lines.append(f"class {name}({bases})")
                if obj.__module__.startswith("agentprobe"):
                    lines.extend(_members(obj))
            elif callable(obj):
                lines.append(f"{_def(obj)} {name}{_signature(obj)}")
            elif isinstance(obj, dict):  # its keys are the API, the text they map to isn't
                lines.append(f"{name}: keys {', '.join(sorted(obj))}")
            else:
                lines.append(f"{name} = {obj!r}")
        lines.append("")
    return "\n".join(lines)


def test_public_api_matches_snapshot() -> None:
    expected = SNAPSHOT.read_text(encoding="utf-8")
    actual = current_api()
    assert actual == expected, (
        "The stable public API changed. If intended, run "
        "`python tests/test_api_snapshot.py --update`, commit the file, and check "
        "docs/stability.md: removals, renames and changed parameters need a "
        "deprecation first."
    )


def test_async_to_sync_change_is_detected(monkeypatch: Any) -> None:
    """A sync replacement for an async method is caught, even when it copies the
    original's metadata and signature with ``functools.wraps``."""
    import functools

    from agentprobe.probe import Probe

    original = Probe.arun

    @functools.wraps(original)  # keeps __wrapped__ pointing at the async original
    def arun(*args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError

    assert not inspect.iscoroutinefunction(arun)
    assert inspect.signature(arun) == inspect.signature(original)
    monkeypatch.setattr(Probe, "arun", arun)
    actual = current_api()
    assert actual != SNAPSHOT.read_text(encoding="utf-8")
    assert "    def arun(self, agent, input=<no input>, *args" in actual


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        sys.exit("usage: python tests/test_api_snapshot.py --update")
    SNAPSHOT.write_text(current_api(), encoding="utf-8")
    print(f"wrote {SNAPSHOT}")
