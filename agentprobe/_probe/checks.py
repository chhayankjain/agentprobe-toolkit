"""Checks on the arguments a test passes, and matching them with recorded calls."""

from __future__ import annotations

import inspect
import json
import math
import re
from typing import Any

from agentprobe._probe.records import CallRecord
from agentprobe._probe.values import _has_opaque, _short
from agentprobe.errors import ProbeError
from agentprobe.scripted_model import ModelCallRecord


def _same_call_args(actual: object, expected: object) -> bool:
    """Match parsed JSON without recursing or treating booleans as numbers."""
    pending = [(actual, expected)]
    while pending:
        value, wanted = pending.pop()
        if isinstance(value, dict):
            if not isinstance(wanted, dict) or value.keys() != wanted.keys():
                return False
            pending.extend((v, wanted[k]) for k, v in value.items())
        elif isinstance(value, list):
            if not isinstance(wanted, (list, tuple)) or len(value) != len(wanted):
                return False
            pending.extend(zip(value, wanted))
        elif isinstance(value, bool) or isinstance(wanted, bool):
            if value is not wanted:
                return False
        elif value != wanted:
            return False
    return True


def _matches_call_args(call: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Match the JSON object seen by the agent without changing the recorded arguments."""
    try:
        arguments = call["raw_args"] if call["args"] is None else json.dumps(call["args"])
        actual = json.loads(arguments)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return False
    return isinstance(actual, dict) and _same_call_args(actual, expected)


def _ambiguous_result_id(
    requests: list[ModelCallRecord],
    issued: ModelCallRecord,
    following: ModelCallRecord,
    cid: str,
    timeline: dict[tuple[int, int], tuple[int, int | None]],
) -> bool:
    """A tool result identifies its call by ID, without the issuing model: it's
    ambiguous when another model had returned a call with that ID before the
    follow-up request started. A call handed back after it can't be the one answered.
    A served call with no recorded return counts as handed back: without that evidence,
    the result can't be told apart (unassessed), never a pass."""
    following_start = timeline.get((following.model, following.index), (None, None))[0]
    for r in requests:
        if (
            r.model == issued.model
            or r.outcome != "served"
            or not any(c["id"] == cid for c in r.returned_tool_calls)
        ):
            continue
        ticks = timeline.get((r.model, r.index))
        if following_start is not None and ticks is not None:
            if ticks[1] is None or ticks[1] < following_start:
                return True
        elif (
            r.run_index is not None
            and following.run_index is not None
            and r.run_index < following.run_index
        ):
            return True  # no timeline: fall back to the start order
    return False


def _count(name: str, value: Any, *, allow_none: bool) -> int | None:
    """A positive whole number of calls, or ``None`` (every call) where allowed.
    Zero, negatives, fractions, booleans and non-finite values are rejected: a
    rule that can never inject must not be able to count as exercised."""
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        allowed = "a positive whole number or None" if allow_none else "a positive whole number"
        raise ProbeError(f"{name} must be {allowed}, got {value!r}")
    return value


def _finite_number(name: str, value: Any, *, low: float, high: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProbeError(f"{name} must be a finite number, got {value!r}")
    if value < low or (high is not None and value > high):
        bound = f"between {low:g} and {high:g}" if high is not None else f">= {low:g}"
        raise ProbeError(f"{name} must be {bound}, got {value!r}")
    return float(value)


def _compile(pattern: str | re.Pattern[str], flags: int) -> re.Pattern[str]:
    """Compile *pattern*, raising ProbeError (not re.error) for an invalid one."""
    if isinstance(pattern, re.Pattern):
        if flags and pattern.flags & flags != flags:
            raise ProbeError("pass flags inside re.compile(), not with a compiled pattern")
        return pattern
    try:
        return re.compile(pattern, flags)
    except re.error as exc:
        raise ProbeError(f"invalid regular expression {pattern!r}: {exc}") from None


def _signature_of(tool: Any) -> inspect.Signature | None:
    """Parameters of a wrapped tool, so ``f("42")`` and ``f(order_id="42")`` match."""
    from agentprobe._intercept import _langchain

    if _langchain() is not None:  # cached: no failed import per call
        from langchain_core.tools import BaseTool
    else:
        BaseTool = None  # type: ignore[assignment,misc]  # noqa: N806
    try:
        if BaseTool is not None and isinstance(tool, BaseTool):
            names = list(tool.args)
            return inspect.Signature(
                [inspect.Parameter(n, inspect.Parameter.POSITIONAL_OR_KEYWORD) for n in names]
            )
        return inspect.signature(tool)
    except Exception:  # noqa: BLE001 - builtins, odd callables, schema errors
        return None


def _normalize_call(
    sig: inspect.Signature | None, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[tuple[Any, ...], dict[str, Any]] | None:
    """Positional values that have no name, and every named value, per *sig*.

    Without a signature the call is returned as given. Returns ``None`` when the
    arguments don't fit the signature.
    """
    if sig is None:
        return tuple(args), dict(kwargs)
    try:
        bound = sig.bind_partial(*args, **kwargs)
    except TypeError:
        return None
    positional: list[Any] = []
    named: dict[str, Any] = {}
    for pname, value in bound.arguments.items():
        kind = sig.parameters[pname].kind
        if kind is inspect.Parameter.POSITIONAL_ONLY:
            positional.append(value)
        elif kind is inspect.Parameter.VAR_POSITIONAL:
            positional.extend(value)
        elif kind is inspect.Parameter.VAR_KEYWORD:
            named.update(value)
        else:
            named[pname] = value
    return tuple(positional), named


def _match_call(call: CallRecord, args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool | None:
    """True if *call* matches, False if it doesn't, None if it can't be decided."""
    actual = _normalize_call(call.signature, call.exact_args, call.exact_kwargs)
    expected = _normalize_call(call.signature, args, kwargs)
    if actual is None or expected is None:
        actual = (tuple(call.exact_args), dict(call.exact_kwargs))
        expected = (tuple(args), dict(kwargs))
    (a_pos, a_named), (e_pos, e_named) = actual, expected
    undecided = False
    if len(a_pos) != len(e_pos):
        return False
    pairs = list(zip(a_pos, e_pos))
    for k, v in e_named.items():
        if k not in a_named:
            return False
        pairs.append((a_named[k], v))
    for a, e in pairs:
        if a != e:
            if _has_opaque(a):
                undecided = True
            else:
                return False
    return None if undecided else True


def _call_args(c: CallRecord) -> str:
    """Render the frozen argument snapshot (never the live objects)."""

    def show(v: Any) -> str:
        if isinstance(v, dict) and set(v) == {"type", "repr"}:
            return str(v["repr"])[:40]
        return _short(v, 40)

    parts = [show(a) for a in c.args] + [f"{k}={show(v)}" for k, v in c.kwargs.items()]
    return ", ".join(parts)
