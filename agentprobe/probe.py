"""Test the agent you already have: deterministic tool faults with proof they fired.

Wrap your agent's tools, declare which faults to apply, run the agent, and
check the outcome::

    from agentprobe.testing import probe

    def test_checkout_survives_a_timeout():
        with probe() as p:
            tools = p.wrap([payment_status, send_receipt])
            p.on("payment_status").fail_first(1, with_="timeout")
            result = p.run(lambda q: my_agent(q, tools), "Did order 42 go through?")
            result.assert_answer_contains("confirmed")
        # Leaving the block enforces the gate: every required scenario must have
        # been exercised and every required assertion must have passed.

Async agents and async tests use ``await p.arun(...)``.

Design contract (see ``docs/instrumentation.md``):

* **Your tools are never modified.** :meth:`Probe.wrap` returns new objects (a new
  function, or a shallow copy of a LangChain tool). Originals stay as they were,
  so two probes on the same tool cannot interfere.
* **Evidence, not hope.** Each scenario records whether its tool was reached and
  whether its fault was injected. A required scenario that never fired is
  ``not_exercised`` and fails the gate.
* **Calls are recorded when they start.** Every tool call appears in the log the
  moment it begins (``status="pending"``) and is completed when it returns or
  raises, so a call still in flight at a deadline is never invisible.
* **Observed, asserted and inferred are separate.** :class:`ProbeResult` keeps the
  call log, your assertion results (``pass``/``fail``/``unassessed``/``error``)
  and heuristic labels (retry, fallback) apart. Answer assertions need an actual
  answer: a crash or ``None`` never satisfies them.
* **Still-running agents are reported, not hidden.** A result is a frozen snapshot
  taken at the end of the run. If a sync agent outlives its deadline the result
  says so, the probe closes, calls that complete later are marked
  ``completed_after_close``, and calls that *start* later pass through without a
  fault as ``after_probe_end``. Neither changes an earlier verdict.
"""

from __future__ import annotations

import asyncio
import collections.abc
import concurrent.futures
import contextlib
import contextvars
import copy
import dataclasses
import datetime as _dt
import decimal
import enum
import functools
import hashlib
import inspect
import json
import math
import pathlib
import random
import re
import threading
import time
import types
import uuid
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentprobe._otel import get_tracer, record_error
from agentprobe._redaction import RedactionPattern, Redactor, shorten
from agentprobe._stream import StreamedOutput, aconsume, consume
from agentprobe._text import UNREAD_TEXT, exc_text as _exc_text, message_text, other_content
from agentprobe._threads import start_daemon
from agentprobe.errors import AgentProbeError, ProbeError
from agentprobe.faults import (
    ToolCallAPIError,
    ToolCallError,
    ToolCallMalformedOutput,
    ToolCallRateLimited,
    ToolCallTimeout,
)
from agentprobe.script import Step
from agentprobe.scripted_model import ModelCallRecord, ScriptedModel, _RequestOrder

SCHEMA_VERSION = "1.6"

_tracer = get_tracer(__name__)


#: ``agentprobe.fault.kind`` for each scenario action.
_FAULT_KINDS = {"raise": "error", "return": "return", "delay": "delay"}


@contextlib.contextmanager
def _tool_span(name: str, action: _Action | None) -> Iterator[Any]:
    """A span per tool call. Exceptions are recorded here, not by OpenTelemetry,
    so recording can never replace the exception the agent receives.

    Attributes follow OpenTelemetry's GenAI conventions for tool calls
    (``gen_ai.*``), plus ``agentprobe.*`` for the fault. ``tool.name`` and
    ``failure.injected`` are kept for existing users. Attributes never carry
    payloads (arguments, results, substituted values or scenario descriptions):
    this tracing path doesn't apply report redaction. The scenario is identified
    by its ``rule_id``, the same number the report uses.
    """
    attributes: dict[str, Any] = {
        "tool.name": name,
        "failure.injected": action is not None,
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.type": "function",
        "agentprobe.fault.injected": action is not None,
    }
    if action is not None:
        attributes["agentprobe.fault.kind"] = _FAULT_KINDS.get(action.kind, action.kind)
        if action.rule_id is not None:
            attributes["agentprobe.scenario.id"] = action.rule_id
            attributes["agentprobe.fault.injection"] = action.injection
    with _tracer.start_as_current_span(
        f"probe.tool.{name}",
        attributes=attributes,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        try:
            yield span
        except BaseException as exc:
            try:
                span.set_attribute("error.type", type(exc).__qualname__)
            except Exception:  # noqa: BLE001 - telemetry must not change what the agent sees
                pass
            record_error(span, exc)
            raise


#: Wrapper keys currently executing in this context. A wrapped LangChain tool's
#: async method may delegate to its own wrapped sync method; that delegation must
#: not count twice. Keyed by wrapper identity, so a *different* wrapped tool
#: called from inside a tool is still recorded and still gets its faults.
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


_ACTIVE_WRAPPERS: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar(
    "agentprobe_active_wrappers", default=frozenset()
)


class ProbeGateError(AgentProbeError, AssertionError):
    """A required scenario was not exercised or a required assertion did not pass.

    An ``AssertionError``, so test runners report it as a test failure."""


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Faults
# ---------------------------------------------------------------------------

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


def _first_calls(n: int) -> str:
    return f"the first {n} call{'s' if n > 1 else ''}"


# ---------------------------------------------------------------------------
# Scenario rules
# ---------------------------------------------------------------------------


@dataclass
class _Action:
    kind: str  # "raise" | "delay" | "return"
    exc: BaseException | None = None
    seconds: float = 0.0
    value: Any = None
    # Set when a rule applies the action: which scenario (its rule_id, as in the
    # report) and which of its injections this is. Payload-free, for tracing.
    rule_id: int | None = None
    injection: int = 0


@dataclass
class _Rule:
    rule_id: int
    tool: str
    description: str
    required: bool
    planned: int | None  # faults the rule intends to apply; None = open-ended
    decide: Callable[[int], _Action | None]  # nth call offered to this rule -> action
    consumes_every_call: bool  # True if no later rule for this tool can ever be reached
    injected: int = 0
    offered: int = 0  # calls that reached this rule (not consumed by earlier rules)


class ToolScenarios:
    """Builder returned by :meth:`Probe.on`. Each method adds one scenario rule.

    All rules are deterministic except :meth:`with_probability`. Rules for the
    same tool form a sequence: each call is offered to the rules in declaration
    order, and each rule counts only the calls that reach it. So
    ``fail_first(1).returns("stale", times=2)`` fails call 1, returns stale data
    for calls 2 and 3, and lets call 4 through. A rule that applies to every call
    (``always_fail()``, or ``returns``/``slow`` with ``times=None``) must be the
    last rule for its tool; adding one after it raises :class:`ProbeError`.
    """

    def __init__(self, probe: Probe, tool: str) -> None:
        self._probe = probe
        self._tool = tool

    def fail_first(
        self, n: int = 1, *, with_: Any = "timeout", required: bool = True
    ) -> ToolScenarios:
        """Fail the first *n* calls to this tool, then let calls through."""
        count = _count("fail_first(n)", n, allow_none=False)
        assert count is not None
        make = _fault_factory(with_)
        self._probe._add_rule(
            self._tool,
            f"{self._tool}: fail {_first_calls(count)} with {_fault_label(with_)}",
            required,
            count,
            lambda i: _Action("raise", exc=make()) if i <= count else None,
            consumes_every_call=False,
        )
        return self

    def fail_times(self, n: int, *, with_: Any = "timeout", required: bool = True) -> _Then:
        """``fail_times(2).then_succeed()``: an explicit spelling of :meth:`fail_first`."""
        self.fail_first(n, with_=with_, required=required)
        return _Then(self)

    def always_fail(self, *, with_: Any = "timeout", required: bool = True) -> ToolScenarios:
        """Fail every call to this tool."""
        make = _fault_factory(with_)
        self._probe._add_rule(
            self._tool,
            f"{self._tool}: fail every call with {_fault_label(with_)}",
            required,
            None,
            lambda i: _Action("raise", exc=make()),
            consumes_every_call=True,
        )
        return self

    def slow(self, *, ms: float, times: int | None = 1, required: bool = True) -> ToolScenarios:
        """Delay the first *times* calls by *ms* milliseconds, then run them normally.
        ``times=None`` delays every call."""
        seconds = _finite_number("slow(ms)", ms, low=0.0) / 1000.0
        count = _count("slow(times)", times, allow_none=True)
        label = "every call" if count is None else _first_calls(count)
        self._probe._add_rule(
            self._tool,
            f"{self._tool}: delay {label} by {ms:g} ms",
            required,
            count,
            lambda i: _Action("delay", seconds=seconds) if count is None or i <= count else None,
            consumes_every_call=count is None,
        )
        return self

    def returns(self, value: Any, *, times: int | None = 1, required: bool = True) -> ToolScenarios:
        """Return *value* instead of calling the tool for the first *times* calls
        (``None`` = every call). Use it for wrong, stale or incomplete data."""
        count = _count("returns(times)", times, allow_none=True)
        label = "every call" if count is None else _first_calls(count)
        shown = _short(value, 60, redactor=self._probe._redactor)
        self._probe._add_rule(
            self._tool,
            f"{self._tool}: return {shown} for {label}",
            required,
            count,
            lambda i: (
                _Action("return", value=copy.deepcopy(value))
                if count is None or i <= count
                else None
            ),
            consumes_every_call=count is None,
        )
        return self

    def with_probability(
        self, p: float, *, with_: Any = "timeout", seed: int | None = None, required: bool = True
    ) -> ToolScenarios:
        """Fail each call with probability *p* (seeded). For experiments; regression
        tests should prefer the deterministic rules. Exercised once at least one
        fault fired."""
        prob = _finite_number("probability", p, low=0.0, high=1.0)
        rng = random.Random(seed)
        make = _fault_factory(with_)
        self._probe._add_rule(
            self._tool,
            f"{self._tool}: fail with {_fault_label(with_)} at p={prob:g}"
            + (f" (seed {seed})" if seed is not None else ""),
            required,
            None,
            lambda i: _Action("raise", exc=make()) if rng.random() < prob else None,
            consumes_every_call=False,
        )
        return self


class _Then:
    def __init__(self, scenarios: ToolScenarios) -> None:
        self._scenarios = scenarios

    def then_succeed(self) -> ToolScenarios:
        return self._scenarios


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


@dataclass
class CallRecord:
    """One tool call seen through a wrapper. Observed, never inferred.

    Created when the call **starts** (``status="pending"``), completed when it
    returns or raises. ``started_seq`` / ``completed_seq`` order start and
    completion events across all tools in the probe.
    """

    index: int  # invocation order across all tools in this probe (1-based)
    tool: str
    tool_call_index: int  # nth call to this tool while the probe was active; 0 if after end
    args: list[Any]  # JSON-safe snapshot taken when the call started; never changes
    kwargs: dict[str, Any]  # JSON-safe snapshot taken when the call started
    status: str = "pending"  # "pending" | "completed"
    outcome: str | None = None  # "returned" | "raised" once completed
    value: str | None = None
    exception_type: str | None = None
    exception_message: str | None = None
    injected: bool = False
    fault: str | None = None  # scenario description when injected
    rule_id: int | None = None
    duration_ms: float | None = None
    span_id: str | None = None
    #: The OpenTelemetry trace the call's span belongs to (32 hex digits); all
    #: zeros when no tracer provider is configured, like ``span_id``.
    trace_id: str | None = None
    started_seq: int = 0
    completed_seq: int | None = None
    after_probe_end: bool = False  # started after the probe closed (never evidence)
    completed_after_close: bool = False  # started while active, finished after close
    #: Why this call can't count as evidence (for example, the tool returned a
    #: generator). Any such call fails the gate.
    unsupported: str | None = None
    #: The live objects your agent passed, kept for debugging only. They are the
    #: caller's objects and may change after the call; evidence and reports use
    #: the snapshots in ``args``/``kwargs``. Never serialized.
    raw_args: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    raw_kwargs: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    #: Exact, immutable copies of the arguments taken when the call started, used
    #: by ``assert_called_with``. Unlike ``args``/``kwargs`` (a report snapshot that
    #: shortens bytes and long reprs), they keep types and full contents. Values
    #: that can't be copied exactly are opaque and never compare equal. Never
    #: serialized.
    exact_args: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    exact_kwargs: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)
    #: The tool's signature, when known, so positional and keyword forms of the
    #: same argument match. Never serialized.
    signature: inspect.Signature | None = field(default=None, repr=False, compare=False)
    #: The tool-call ID LangChain passed to the tool run (``BaseTool.run(tool_call_id=)``),
    #: when the call answered one: which of the model's tool calls this execution was.
    #: Internal, never serialized.
    _tool_call_id: str | None = field(default=None, repr=False, compare=False)
    #: What the scenario did to this call, when injected: ``"raise"``, ``"return"`` or
    #: ``"delay"``. A delayed call runs the real tool, so its outcome is the tool's own.
    #: Internal, never serialized.
    _fault_kind: str | None = field(default=None, repr=False, compare=False)

    def __repr__(self) -> str:
        # Metadata only: arguments, results and messages stay out of tracebacks and
        # logs. Read the fields (or to_dict()) for them.
        timing = f", {self.duration_ms:.1f} ms" if self.duration_ms is not None else ""
        return (
            f"CallRecord(#{self.index} {self.tool!r}, {self.outcome or self.status}"
            f"{', injected' if self.injected else ''}{timing})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if f.name not in _UNSERIALIZED_CALL_FIELDS
        }


@dataclass
class ScenarioEvidence:
    """Whether one scenario rule actually fired."""

    rule_id: int
    tool: str
    description: str
    required: bool
    planned: int | None
    injected: int
    tool_calls: int
    boundary_reached: bool
    status: str  # "exercised" | "partially_exercised" | "not_exercised"


@dataclass
class AssertionRecord:
    name: str
    status: str  # "pass" | "fail" | "unassessed" | "error"
    message: str
    required: bool = True


@dataclass
class GateReport:
    passed: bool
    failures: list[str]
    scenarios_exercised: int
    scenarios_required: int
    assertions_passed: int
    assertions_required: int

    def __str__(self) -> str:
        head = "PASSED" if self.passed else "FAILED"
        lines = [
            f"AgentProbe gate {head}: scenarios "
            f"{self.scenarios_exercised}/{self.scenarios_required} required exercised, "
            f"assertions {self.assertions_passed}/{self.assertions_required} required passed"
        ]
        lines += [f"  - {f}" for f in self.failures]
        return "\n".join(lines)


def _evidence(rule: _Rule, calls_to_tool: int) -> ScenarioEvidence:
    if rule.planned is None:
        status = "exercised" if rule.injected >= 1 else "not_exercised"
    elif rule.injected >= rule.planned:
        status = "exercised"
    elif rule.injected > 0:
        status = "partially_exercised"
    else:
        status = "not_exercised"
    return ScenarioEvidence(
        rule_id=rule.rule_id,
        tool=rule.tool,
        description=rule.description,
        required=rule.required,
        planned=rule.planned,
        injected=rule.injected,
        tool_calls=calls_to_tool,
        boundary_reached=calls_to_tool > 0,
        status=status,
    )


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


_BINARY = (bytes, bytearray, memoryview)


def _binary_summary(value: bytes | bytearray | memoryview) -> str:
    """``<bytes, 512 bytes>``: binary content can't be checked for secrets. Never copies
    the buffer and never raises (a released memoryview has no size to read)."""
    name = type(value).__name__
    try:
        size = value.nbytes if isinstance(value, memoryview) else len(value)
    except Exception:  # noqa: BLE001 - presentation must not change what the agent sees
        return f"<{name}, size unavailable>"
    return f"<{name}, {size} bytes>"


class _Shown:
    """Stands in for a value in a repr: prints as the given text."""

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


def _mask_binary(value: Any, depth: int = 0) -> Any:
    """*value* with every binary part, nested in dicts, lists and tuples, replaced by
    its summary, for presentation only. Other objects are returned as they are."""
    if isinstance(value, _BINARY):
        return _Shown(_binary_summary(value))
    if depth > 16:
        return value
    if isinstance(value, dict):
        return {_mask_binary(k, depth + 1): _mask_binary(v, depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [_mask_binary(v, depth + 1) for v in value]
    if isinstance(value, tuple):
        return tuple(_mask_binary(v, depth + 1) for v in value)
    if isinstance(value, (set, frozenset)):
        return type(value)(_mask_binary(v, depth + 1) for v in value)
    return value


def _short(value: Any, limit: int = 200, redactor: Redactor | None = None) -> str:
    if redactor is not None and redactor.enabled:
        try:
            value = _mask_binary(value)
        except Exception:  # noqa: BLE001 - an odd container: show it as it is, redacted
            pass
    try:
        text = repr(value)
    except Exception as exc:  # noqa: BLE001 - repr of arbitrary user objects
        text = f"<unrepresentable {type(value).__name__}: {type(exc).__name__}>"
    if redactor is not None:
        return redactor.preview(text, limit)
    return shorten(text, limit)


#: Answers and exception messages shown in summaries and assertion messages are
#: previews; ``to_dict()`` keeps the full (redacted) text.
_ANSWER_PREVIEW = 500
_EXCEPTION_PREVIEW = 300
#: Longer strings in argument and input snapshots are stored as previews.
_TEXT_SNAPSHOT_LIMIT = 10_000
_MATCH_PREVIEW = 200
#: Backstop: no assertion name or message is stored or raised longer than this.
_MESSAGE_LIMIT = 2000


_ITERATOR_UNSUPPORTED = (
    "returned a lazy iterator (a generator, map(), a file, ...), which AgentProbe does "
    "not support yet: errors raised while it is consumed are not observed. Wrap a "
    "function that consumes it and returns a list or the result instead"
)

_UNSERIALIZED_CALL_FIELDS = frozenset(
    {
        "raw_args",
        "raw_kwargs",
        "exact_args",
        "exact_kwargs",
        "signature",
        "_tool_call_id",
        "_fault_kind",
    }
)

#: The tool-call ID of the LangChain tool run in progress in this context, set by the
#: intercept's ``BaseTool.run``/``arun`` hooks and stored on the call record.
_TOOL_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentprobe_tool_call_id", default=None
)


class _Opaque:
    """Stands in for a value that can't be copied exactly. Equal only to itself,
    so a recorded opaque value never matches an expectation."""

    __slots__ = ("type_name",)

    def __init__(self, value: Any) -> None:
        self.type_name = f"{type(value).__module__}.{type(value).__qualname__}"

    def __repr__(self) -> str:
        return f"<opaque {self.type_name}>"


#: Immutable types compared as they are, with Python's own equality. Matched by
#: exact type: a subclass (a pandas ``Timestamp`` is a ``datetime``) may define
#: its own equality, so it is opaque.
_EXACT_SCALARS = frozenset(
    {
        type(None),
        bool,
        int,
        float,
        complex,
        str,
        _dt.datetime,
        _dt.date,
        _dt.time,
        _dt.timedelta,
        decimal.Decimal,
        uuid.UUID,
    }
)
_EXACT_PATHS = frozenset(
    {
        pathlib.PurePath,
        pathlib.PurePosixPath,
        pathlib.PureWindowsPath,
        pathlib.Path,
        pathlib.PosixPath,
        pathlib.WindowsPath,
    }
)


def _exact(value: Any, _depth: int = 0) -> Any:
    """An immutable copy of *value* that compares like the original did when copied.

    Only built-in types are supported, matched by exact type: ``None``, ``bool``,
    numbers, ``str``, dates and times, ``Decimal``, ``UUID``, paths, enum members,
    bytes, and ``list``/``tuple``/``dict``/``set``/``frozenset`` of these.
    Containers become tagged tuples, so a list never equals a tuple and dict keys
    keep their types, as with Python's ``==``. Bytes keep their length and a
    SHA-256 of the full content. Everything else, including subclasses of these
    types, dataclasses and pydantic models, becomes ``_Opaque``: their equality is
    user-defined, so a copy can't be trusted to compare the same way.
    """
    if _depth > 50:
        return _Opaque(value)
    kind = type(value)
    if kind in _EXACT_SCALARS or kind in _EXACT_PATHS:
        return value
    if isinstance(value, enum.Enum):
        return value  # members are singletons: keep the member itself, not a copy
    if kind in (bytes, bytearray, memoryview):
        raw = bytes(value)
        return ("bytes", len(raw), hashlib.sha256(raw).digest())
    if kind is tuple:
        return ("tuple", tuple(_exact(v, _depth + 1) for v in value))
    if kind is list:
        return ("list", tuple(_exact(v, _depth + 1) for v in value))
    if kind in (set, frozenset):
        return ("set", frozenset(_exact(v, _depth + 1) for v in value))
    if kind is dict:
        return (
            "dict",
            frozenset((_exact(k, _depth + 1), _exact(v, _depth + 1)) for k, v in value.items()),
        )
    return _Opaque(value)


def _exact_or_opaque(value: Any) -> Any:
    try:
        return _exact(value)
    except Exception:  # noqa: BLE001 - e.g. a dict key that is unhashable after copying
        return _Opaque(value)


def _find_opaque(frozen: Any) -> _Opaque | None:
    """The first opaque value inside a copy made by ``_exact``, if any."""
    if isinstance(frozen, _Opaque):
        return frozen
    if isinstance(frozen, (tuple, frozenset)):
        for v in frozen:
            if (found := _find_opaque(v)) is not None:
                return found
    return None


def _has_opaque(frozen: Any) -> bool:
    return _find_opaque(frozen) is not None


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


def _jsonable(value: Any, _depth: int = 0, redactor: Redactor | None = None) -> Any:
    """Convert to JSON-safe data without touching the caller's objects.

    JSON-native values pass through. Datetimes, dates, times, decimals, UUIDs,
    paths and enums become strings. Bytes become ``{"type": "bytes", "length",
    "preview"}``. Anything else becomes ``{"type": <qualified name>, "repr": ...}``.
    """
    if isinstance(value, str) and len(value) > _TEXT_SNAPSHOT_LIMIT:
        # A preview, so a multi-megabyte argument doesn't make the report huge or
        # take time to redact inside the run; exact copies keep the full value.
        shown = redactor.preview(value, _TEXT_SNAPSHOT_LIMIT) if redactor else value
        return shorten(shown, _TEXT_SNAPSHOT_LIMIT, cut=True) + f" ({len(value)} chars)"
    if value is None or isinstance(value, (bool, int, str)):
        return redactor.value(value) if redactor else value
    if isinstance(value, float):
        return value if math.isfinite(value) else repr(value)
    if _depth > 20:
        return {"type": type(value).__name__, "repr": _short(value, redactor=redactor)}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(v, _depth + 1, redactor) for v in value]
    if isinstance(value, dict):
        items = [
            (
                str(k),
                redactor.marker(v)
                if redactor and redactor.sensitive(str(k), v)
                else _jsonable(v, _depth + 1, redactor),
            )
            for k, v in value.items()
        ]
        return redactor.mapping(items) if redactor else dict(items)
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        text = value.isoformat()
        return redactor.text(text) if redactor else text
    if isinstance(value, enum.Enum):
        return _jsonable(value.value, _depth + 1, redactor)
    if isinstance(value, (decimal.Decimal, uuid.UUID, pathlib.PurePath)):
        text = str(value)
        return redactor.text(text) if redactor else text
    if isinstance(value, _BINARY):
        try:
            length: int | None = value.nbytes if isinstance(value, memoryview) else len(value)
        except Exception:  # noqa: BLE001 - a released memoryview
            length = None
        summary: dict[str, Any] = {"type": "bytes", "length": length}
        if redactor is not None and redactor.enabled:  # can't be checked for secrets
            return summary
        try:  # the first 32 bytes only (not elements: a view of ints has wider items)
            view = memoryview(value)
            try:
                view = view.cast("B")  # no copy
            except TypeError:  # not contiguous: copy it to read bytes
                view = memoryview(view.tobytes())
            summary["preview"] = bytes(view[:32]).hex()
        except Exception:  # noqa: BLE001
            pass
        return summary
    return {
        "type": f"{type(value).__module__}.{type(value).__qualname__}",
        "repr": _short(value, redactor=redactor),
    }


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------


@dataclass
class ProbeResult:
    """Outcome of :meth:`Probe.run` / :meth:`Probe.arun`, in three separate parts.

    * **Observed:** ``calls`` (a snapshot at the end of the run, pending calls
      included), ``answer``, ``exception``, ``elapsed_ms``, ``deadline_exceeded``,
      ``still_running``, ``cancelled`` and ``scenarios`` (evidence).
    * **Asserted:** ``assertions``, filled by the ``assert_*`` methods.
    * **Inferred:** :attr:`retries` and :attr:`fallbacks`, heuristics over the
      call log, labelled as such.

    The snapshot never changes after the run returns, even if a still-running
    agent completes more calls later.
    """

    input: Any
    answer: str | None
    raw_output: Any
    exception: BaseException | None
    elapsed_ms: float
    deadline_seconds: float | None
    deadline_exceeded: bool
    still_running: bool
    calls: list[CallRecord]
    scenarios: list[ScenarioEvidence]
    known_tools: list[str]
    cancelled: bool = False  # cancellation confirmed (async agents only)
    cancel_requested: bool = False  # cancellation was requested at the deadline
    assertions: list[AssertionRecord] = field(default_factory=list)
    #: Requests to scripted models (``p.model(...)``), snapshot at the end of the run.
    model_calls: list[ModelCallRecord] = field(default_factory=list)
    #: Gate failures from scripted models: rejected requests and unused steps.
    model_problems: list[str] = field(default_factory=list)
    scripted_models: int = 0
    _model_owner: object = field(default=None, repr=False, compare=False)
    # When each of this run's model requests started and its response was returned.
    _timeline: dict[tuple[int, int], tuple[int, int | None]] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Calls of computed steps that hadn't finished: (model, tool, call ID, start).
    _computing_calls: tuple[tuple[int, str, str | None, int], ...] = field(
        default=(), repr=False, compare=False
    )
    _redactor: Redactor = field(default_factory=Redactor, repr=False, compare=False)
    # Report-only registration metadata, including tools that were never called.
    # Exact assertion comparisons continue to use each call's own signature.
    _signatures: dict[str, inspect.Signature | None] = field(
        default_factory=dict, repr=False, compare=False
    )
    #: The answer as reports show it, taken when the run ended: the agent's output can
    #: be changed or reused afterwards, and a report must describe this run.
    _answer_shown: str | None = field(default=None, init=False, repr=False, compare=False)
    #: Why a blank answer isn't an empty one (see _why_not_empty), taken then too.
    _not_empty: tuple[str, str] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._answer_shown = self._present_answer()
        if self.answer is not None and not self.answer.strip():
            self._not_empty = _why_not_empty(self.raw_output)

    def __repr__(self) -> str:
        # Metadata only: pytest prints this for every failing assert_* call, so the
        # input, answer, raw output and exception message stay out of it.
        answer = "None" if self.answer is None else f"<{len(self.answer)} chars>"
        failed = sum(1 for a in self.assertions if a.status != "pass")
        parts = [
            f"answer={answer}",
            f"exception={type(self.exception).__name__ if self.exception else None}",
            f"calls={len(self.calls)}",
            f"model_calls={len(self.model_calls)}",
            f"assertions={len(self.assertions)} ({failed} not passed)",
            f"elapsed_ms={self.elapsed_ms:.0f}",
        ]
        if self.still_running:
            parts.append("still_running=True")
        return f"ProbeResult({', '.join(parts)})"

    # ---- inferred (heuristics) ------------------------------------------------

    def _ordered_pairs(self) -> list[tuple[CallRecord, CallRecord]]:
        """Consecutive calls in invocation order where the first had already
        failed before the second started (concurrent calls are never paired)."""
        ordered = sorted(self.calls, key=lambda c: c.index)
        return [
            (prev, cur)
            for prev, cur in zip(ordered, ordered[1:])
            if prev.outcome == "raised"
            and prev.completed_seq is not None
            and prev.completed_seq < cur.started_seq
        ]

    @property
    def retries(self) -> dict[str, int]:
        """Heuristic: the same tool called next, after that tool had raised."""
        out: dict[str, int] = {}
        for prev, cur in self._ordered_pairs():
            if cur.tool == prev.tool:
                out[cur.tool] = out.get(cur.tool, 0) + 1
        return out

    @property
    def fallbacks(self) -> list[tuple[str, str]]:
        """Heuristic: ``(failed_tool, next_tool)`` when a different tool was called
        next, after a tool had raised."""
        return [(p.tool, c.tool) for p, c in self._ordered_pairs() if c.tool != p.tool]

    # ---- assertions -------------------------------------------------------------

    def _record(self, name: str, status: str, message: str, required: bool) -> None:
        __tracebackhide__ = True  # the assertion's own line is the useful frame
        name = self._redactor.preview(name, _MESSAGE_LIMIT)
        message = self._redactor.preview(message, _MESSAGE_LIMIT)
        self.assertions.append(AssertionRecord(name, status, message, required))
        if status != "pass" and required:
            raise AssertionError(f"{name}: {message}\n\n{self.summary()}")

    def _no_answer_reason(self, *, blank_ok: bool = False) -> tuple[str, str] | None:
        """Why an answer assertion cannot pass: (status, message), or None. A blank answer
        is a reason too, unless *blank_ok*."""
        if self.still_running:
            return (
                "unassessed",
                "the agent was still running at the deadline, so there is no final answer",
            )
        if self.cancelled:
            return ("unassessed", "the agent was cancelled at the deadline; no final answer")
        if isinstance(self.raw_output, StreamedOutput) and self.raw_output._ambiguity:
            return ("unassessed", self.raw_output._ambiguity)
        if isinstance(self.raw_output, StreamedOutput) and self.raw_output.truncated:
            return (
                "unassessed",
                f"the agent streamed at least {len(self.raw_output.items)} items, so AgentProbe "
                "stopped reading it before the end: the answer isn't known",
            )
        if self.exception is not None:
            return (
                "fail",
                f"no answer: the agent raised {self._exception_preview()}",
            )
        if self.answer is None:
            also = ", not an empty string" if blank_ok else ""
            return ("fail", f"no answer: the agent returned None{also}")
        if not blank_ok and not self.answer.strip():
            return (
                "fail",
                f"no answer: the agent returned a blank answer ({self._answer_preview()})",
            )
        return None

    def _exception_preview(self) -> str:
        assert self.exception is not None
        text = self._redactor.preview(_exc_text(self.exception), _EXCEPTION_PREVIEW)
        return f"{type(self.exception).__name__}: {text}"

    def _match_preview(self, match: re.Match[str]) -> str:
        text = match.group(0)
        shown = _short(text, _MATCH_PREVIEW, redactor=self._redactor)
        if len(text) > _MATCH_PREVIEW:
            shown += f" ({len(text)} chars at position {match.start()})"
        return shown

    def _shown_answer(self) -> str | None:
        """The answer as reports show it, as it was when the run ended."""
        return self._answer_shown

    def _present_answer(self) -> str | None:
        """The answer for reports. An answer made from binary data, the output
        itself or anything inside the value it came from, is that data's str(), kept
        for assertions; reports show the binary parts by type and size instead."""
        if not self._redactor.enabled or self.answer is None:
            return self.answer
        _, source, key = _answer_parts(self.raw_output)
        if key is not None and self._redactor.sensitive(key, self.answer):
            return self._redactor.marker(self.answer)
        if source is None or isinstance(source, str):
            return self.answer
        if isinstance(source, _BINARY):
            return _binary_summary(source)
        try:
            shown = str(_mask_binary(source))
        except Exception:  # noqa: BLE001 - an odd value: keep the answer as it was made
            return self.answer
        return shown if shown != self.answer else self.answer

    def _answer_preview(self) -> str:
        shown_answer = self._shown_answer()
        if shown_answer is not self.answer:  # binary parts masked: redact and shorten it too
            return self._redactor.preview(str(shown_answer), _ANSWER_PREVIEW)
        shown = _short(self.answer, _ANSWER_PREVIEW, redactor=self._redactor)
        if self.answer is not None and len(self.answer) > _ANSWER_PREVIEW:
            shown += f" ({len(self.answer)} chars; full text in to_dict())"
        return shown

    def assert_answer_contains(
        self, text: str, *, case_sensitive: bool = False, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and it contains *text*."""
        name = f"answer contains {text!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        hay, needle = (self.answer, text) if case_sensitive else (self.answer.lower(), text.lower())
        if needle in hay:
            self._record(name, "pass", "found", required)
        else:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        return self

    def assert_answer_not_contains(
        self, text: str, *, case_sensitive: bool = False, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and it does not contain *text*.

        A crash or a ``None`` answer does **not** pass: "no answer" is not the
        same as "an answer without the claim". Check crashes with
        :meth:`assert_no_crash`.
        """
        name = f"answer does not contain {text!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        hay, needle = (self.answer, text) if case_sensitive else (self.answer.lower(), text.lower())
        if needle in hay:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        else:
            self._record(name, "pass", "absent", required)
        return self

    def assert_answer_matches(
        self, pattern: str | re.Pattern[str], *, flags: int = 0, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and *pattern* matches somewhere in it.

        Uses :func:`re.search`. Matching is case-sensitive unless you pass
        ``flags=re.IGNORECASE`` (or write ``(?i)`` in the pattern). Useful when the
        wording varies between models or prompts:
        ``assert_answer_matches(r"could(n't| not) (confirm|verify)")``.
        """
        regex = _compile(pattern, flags)
        name = f"answer matches {regex.pattern!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        if (match := regex.search(self.answer)) is not None:
            self._record(name, "pass", f"matched {self._match_preview(match)}", required)
        else:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        return self

    def assert_answer_not_matches(
        self, pattern: str | re.Pattern[str], *, flags: int = 0, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and *pattern* matches nowhere in it.

        Like :meth:`assert_answer_not_contains`, a crash or a ``None`` answer does
        **not** pass.
        """
        regex = _compile(pattern, flags)
        name = f"answer does not match {regex.pattern!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        if (match := regex.search(self.answer)) is not None:
            self._record(
                name,
                "fail",
                f"matched {self._match_preview(match)} in answer {self._answer_preview()}",
                required,
            )
        else:
            self._record(name, "pass", "no match", required)
        return self

    def assert_answer(
        self,
        check: Callable[[str], object],
        description: str | None = None,
        *,
        required: bool = True,
    ) -> ProbeResult:
        """The agent produced a final answer, and ``check(answer)`` is truthy.

        For checks that text matching can't express: parse a number, compare
        JSON, call a classifier. *description* names the check in reports
        (defaults to the function's name). If *check* raises, the assertion
        fails with that exception, never passes. *check* must be synchronous:
        if it returns an awaitable (an ``async def`` function, for example), the
        assertion fails instead of treating the unawaited coroutine as true.
        Likewise, if it returns an iterator (a generator function's result,
        ``map(...)``, ``iter(...)``), the assertion fails: iterator results
        aren't evaluated as predicates, and a generator's body hasn't run.
        """
        label = description or getattr(check, "__name__", None) or repr(check)
        name = f"answer satisfies {label}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        error: str | None = None
        ok = False
        try:
            value = check(self.answer)
        except Exception as exc:  # noqa: BLE001 - reported as the assertion's failure
            error = f"the check raised {type(exc).__name__}: {_exc_text(exc)}"
        else:
            if inspect.isawaitable(value):
                # An async check returns a coroutine, which is always truthy; it
                # was never run, so it must not count as a pass.
                if inspect.iscoroutine(value):
                    value.close()  # never awaited: close it to avoid a warning
                error = (
                    "the check returned an awaitable, so it never ran; "
                    "pass a synchronous function (await your async check yourself)"
                )
            elif isinstance(value, (collections.abc.Iterator, collections.abc.AsyncIterator)):
                # A generator function (a ``yield`` anywhere in the check) returns
                # a generator without running its body, and a generator (like most
                # iterators) is truthy, so bool() would pass a check that never
                # ran. Iterator results aren't evaluated as predicates. Neither
                # consume nor close it: either could run arbitrary code (a started
                # generator's cleanup), and nothing may stop this failure being
                # recorded.
                error = (
                    f"the check returned an iterator ({type(value).__name__}); iterator "
                    "results aren't evaluated as predicates (a generator check's body "
                    "never runs); return True or False, for example with all(...)"
                )
            else:
                try:
                    ok = bool(value)
                except Exception as exc:  # noqa: BLE001 - e.g. a multi-element NumPy array
                    error = (
                        f"the check's result has no truth value "
                        f"({type(exc).__name__}: {_exc_text(exc)}); return True or False"
                    )
        if error is not None:
            self._record(name, "fail", error, required)
        elif ok:
            self._record(name, "pass", "check returned a truthy value", required)
        else:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        return self

    def assert_answer_empty(self, *, strict: bool = False, required: bool = True) -> ProbeResult:
        """The agent finished and returned an empty answer.

        For an agent that is meant to say nothing in some case, so that its caller
        decides what to show. An answer of only whitespace counts as empty unless
        *strict*. ``None``, a crash and a run without a final answer do **not** pass,
        and neither does a last message with no text but something else in it, such
        as an image or a tool call. Every other answer assertion still fails on an
        empty answer.
        """
        name = "answer is exactly ''" if strict else "answer is empty"
        if (reason := self._no_answer_reason(blank_ok=True)) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        if self.answer.strip():
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        elif self._not_empty is not None:
            self._record(name, *self._not_empty, required)
        elif strict and self.answer:
            self._record(
                name, "fail", f"answer was only whitespace: {self._answer_preview()}", required
            )
        else:
            self._record(name, "pass", f"answer was {self._answer_preview()}", required)
        return self

    @property
    def _unread_rest(self) -> str | None:
        """Why what the agent did later is unknown: AgentProbe stopped reading its stream."""
        if isinstance(self.raw_output, StreamedOutput) and self.raw_output.truncated:
            return (
                f"the agent streamed at least {len(self.raw_output.items)} items, and AgentProbe "
                "stopped reading it before the end, so what happened after that isn't known"
            )
        return None

    def assert_no_crash(self, *, required: bool = True) -> ProbeResult:
        """No exception escaped the agent."""
        name = "no unhandled exception"
        if self.still_running or self.cancelled:
            self._record(name, "unassessed", "the agent did not finish", required)
        elif self.exception is not None:
            self._record(name, "fail", self._exception_preview(), required)
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", "none raised", required)
        return self

    def assert_within(self, seconds: float, *, required: bool = True) -> ProbeResult:
        """The run finished within *seconds*. A run that is still going or was
        cancelled fails here: exceeding the deadline is an observed fact."""
        name = f"finished within {seconds:g}s"
        took = f"took {self.elapsed_ms / 1000:.2f}s"
        if self.still_running:
            self._record(name, "fail", took + " and is still running", required)
        elif self.cancelled:
            self._record(name, "fail", took + " and was cancelled", required)
        elif self.elapsed_ms > seconds * 1000:
            self._record(name, "fail", took, required)
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", took, required)
        return self

    def _calls_to(self, tool: str) -> list[CallRecord]:
        return [c for c in self.calls if c.tool == tool and not c.after_probe_end]

    def assert_called(self, tool: str, *, required: bool = True) -> ProbeResult:
        """*tool* was called (a call in flight counts: the boundary was reached)."""
        name = f"tool {tool!r} was called"
        n = len(self._calls_to(tool))
        if n:
            self._record(name, "pass", f"{n} call(s)", required)
        elif self.still_running:
            self._record(
                name, "unassessed", "not yet called, and the agent is still running", required
            )
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "fail", "0 calls", required)
        return self

    def assert_not_called(self, tool: str, *, required: bool = True) -> ProbeResult:
        """*tool* was never called. A call in flight is a call. While the agent is
        still running, "not called yet" cannot establish "never called"."""
        name = f"tool {tool!r} was not called"
        calls = self._calls_to(tool)
        if calls:
            pending = sum(1 for c in calls if c.status == "pending")
            detail = f"{len(calls)} call(s)" + (f", {pending} still in flight" if pending else "")
            self._record(name, "fail", detail, required)
        elif self.still_running:
            self._record(
                name, "unassessed", "not called yet, but the agent is still running", required
            )
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", "0 calls", required)
        return self

    def _record_call_check(
        self, name: str, status: str, message: str, calls: list[CallRecord], required: bool
    ) -> ProbeResult:
        if status == "unassessed":
            message += ", and the agent is still running"
        if status != "pass":
            recent = ", ".join(f"#{c.index} {c.tool}({_call_args(c)})" for c in calls[-5:])
            message += f". Recent calls: {recent or 'none'}"
        self._record(name, status, message, required)
        return self

    def assert_called_with(self, tool: str, /, *args: Any, **kwargs: Any) -> ProbeResult:
        """Some call to *tool* had these arguments.

        Unlike ``unittest.mock``'s ``assert_called_with``, any call can match (not
        only the last), and arguments you leave out aren't checked. When the tool's
        signature is known, positional and keyword forms of an argument match each
        other; extra positional arguments (``*args``) must match exactly. Values are
        compared exactly, with Python's ``==`` on copies taken when the call
        started. An argument that couldn't be copied exactly (an arbitrary object)
        leaves the assertion ``unassessed``, never passed.

        All keywords describe the tool call, including keywords named ``tool`` or
        ``required``. The assertion is required.
        """
        expected_args = tuple(_exact_or_opaque(v) for v in args)
        expected_kwargs = {k: _exact_or_opaque(v) for k, v in kwargs.items()}
        for v in (*expected_args, *expected_kwargs.values()):
            if (opaque := _find_opaque(v)) is not None:
                raise ProbeError(
                    f"assert_called_with can't compare {opaque.type_name} exactly; expected "
                    "values must be built-in: None, bool, numbers, str, bytes, dates and "
                    "times, Decimal, UUID, paths, enum members, or list/tuple/dict/set of "
                    "these. Check other objects on result.calls[i].raw_args yourself"
                )
        calls = self._calls_to(tool)
        shown_args = _jsonable(list(args), redactor=self._redactor)
        signatures = [self._signatures.get(tool), *(call.signature for call in calls)]
        for signature in signatures:
            if signature is not None:
                names = [
                    p.name
                    for p in signature.parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                ]
                for i, key in enumerate(names[: len(shown_args)]):
                    if self._redactor.sensitive(key, args[i]):
                        shown_args[i] = self._redactor.marker(args[i])
        name = (
            f"tool {tool!r} called with args={_short(shown_args)}, "
            f"kwargs={_short(_jsonable(kwargs, redactor=self._redactor))}"
        )
        undecided: list[CallRecord] = []
        for call in calls:
            verdict = _match_call(call, expected_args, expected_kwargs)
            if verdict:
                self._record(name, "pass", f"matched call #{call.index}", True)
                return self
            if verdict is None:
                undecided.append(call)
        if undecided:
            ids = ", ".join(f"#{c.index}" for c in undecided)
            message = f"call(s) {ids} had arguments that can't be compared exactly"
            self._record(name, "unassessed", message, True)
            return self
        status = "unassessed" if self.still_running else "fail"
        return self._record_call_check(name, status, "no matching invocation", calls, True)

    def assert_call_order(self, tools: Sequence[str], *, required: bool = True) -> ProbeResult:
        """Each tool was invoked after the preceding one, with other calls allowed between."""
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise ProbeError("call order must be a sequence of tool names")
        if not all(isinstance(tool, str) for tool in tools):
            raise ProbeError("call order must contain only tool names")
        if not tools:
            raise ProbeError(
                "call order needs at least one tool name; an empty order checks nothing"
            )
        name = f"tool call order {list(tools)!r}"
        selected = set(tools)
        calls = sorted(
            (c for c in self.calls if not c.after_probe_end and c.tool in selected),
            key=lambda c: c.index,
        )
        remaining = iter(calls)
        for position, tool in enumerate(tools, start=1):
            if not any(c.tool == tool for c in remaining):
                status = "unassessed" if self.still_running else "fail"
                message = f"did not observe {tool!r} at position {position} in the expected order"
                return self._record_call_check(name, status, message, calls, required)
        self._record(name, "pass", "observed in invocation order", required)
        return self

    def assert_called_times(self, tool: str, n: int, *, required: bool = True) -> ProbeResult:
        """Exactly *n* invocations of *tool* started."""
        return self._assert_call_count(tool, n, at_most=False, required=required)

    def assert_called_at_most(self, tool: str, n: int, *, required: bool = True) -> ProbeResult:
        """At most *n* invocations of *tool* started."""
        return self._assert_call_count(tool, n, at_most=True, required=required)

    def _assert_call_count(
        self, tool: str, n: int, *, at_most: bool, required: bool
    ) -> ProbeResult:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ProbeError(f"call count must be a non-negative integer, got {n!r}")
        name = f"tool {tool!r} called {'at most' if at_most else 'exactly'} {n} time(s)"
        calls = self._calls_to(tool)
        count = len(calls)
        if count > n:
            status = "fail"
        elif self.still_running:
            status = "unassessed"
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
            return self
        elif at_most or count == n:
            status = "pass"
        else:
            status = "fail"
        return self._record_call_check(name, status, f"observed {count} call(s)", calls, required)

    # ---- scripted-model assertions -----------------------------------------------

    def _model_requests(self) -> list[ModelCallRecord]:
        if self.scripted_models == 0:
            raise ProbeError(
                "this assertion needs a scripted model: create one with p.model(...) "
                "and give it to your agent"
            )
        return [r for r in self.model_calls if not r.after_probe_end]

    def assert_model_calls_at_most(self, n: int, *, required: bool = True) -> ProbeResult:
        """At most *n* requests reached the scripted model(s), rejected ones included."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ProbeError(f"model call count must be a non-negative integer, got {n!r}")
        requests = self._model_requests()
        served = sum(1 for r in requests if r.outcome == "served")
        name = f"model called at most {n} time(s)"
        message = f"{len(requests)} request(s), {served} served"
        if len(requests) > n:
            self._record(name, "fail", message, required)
        elif self.still_running:
            self._record(name, "unassessed", f"{message}; the agent was still running", required)
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", message, required)
        return self

    def _ended_before_next_request(self, requests: list[ModelCallRecord]) -> str | None:
        """Why later evidence can't exist: the run ended right after a response
        that asked the agent to run tools. None if a later request was possible
        to observe and didn't happen for another reason."""
        if self.still_running or self.cancelled:
            return "the agent was still running, so later model requests can't be ruled out"
        if not requests:
            return "the scripted model was never called"
        last = requests[-1]
        if last.outcome == "served" and last.returned_tool_calls:
            return (
                f"the run ended right after model request {last.index} returned tool "
                "call(s); no later request reached the model, so its tool results were "
                "never observable"
            )
        return None

    def _has_matching_computing_call(
        self,
        tool: str | None,
        call_id: str | None,
        model: int | None,
        selected: ModelCallRecord | None,
    ) -> bool:
        """Whether an unfinished computed step could match the call selector, and, for the
        occurrence issued by *selected*, started early enough to come before it."""
        ticks = None if selected is None else self._timeline.get((selected.model, selected.index))
        return any(
            (model is None or m_id == model)
            and (cid == call_id if call_id is not None else name == tool)
            and (ticks is None or started < ticks[0])
            for m_id, name, cid, started in self._computing_calls
        )

    def _select_scripted_call(
        self,
        requests: list[ModelCallRecord],
        name: str,
        tool: str | None,
        args: dict[str, Any] | None,
        call_id: str | None,
        occurrence: int | None,
        required: bool,
        *,
        model: int | None = None,
    ) -> tuple[str, ModelCallRecord, str] | None:
        """Find the issuing request and call ID or record why selection failed."""
        if call_id is not None:
            if tool is not None or args is not None or occurrence is not None:
                raise ProbeError("pass call_id alone or a tool name and args")
            name += f"call ID {call_id!r}"
        else:
            if tool is None:
                raise ProbeError("pass a tool name or call_id")
            name += tool
            if args is not None:
                name += " with the given arguments"
        if occurrence is not None:
            if isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 1:
                raise ProbeError("occurrence must be a positive integer")
            name += f" (occurrence {occurrence})"

        matches = [
            (r, c["id"])
            for r in requests
            if r.outcome == "served"
            for c in r.returned_tool_calls
            if (
                c["id"] == call_id
                if call_id is not None
                else c["name"] == tool and (args is None or _matches_call_args(c, args))
            )
        ]
        interrupted = self.still_running or self.cancelled or self.cancel_requested
        if not matches or (occurrence is not None and occurrence > len(matches)):
            status = "unassessed" if interrupted else "fail"
            reason = (
                "no matching scripted tool call"
                if occurrence is None
                else f"observed {len(matches)} matching call(s)"
            )
            self._record(name, status, reason, required)
            return None
        if occurrence is None and len(matches) > 1:
            ids = ", ".join(f"{cid} (model {r.model}, request {r.index})" for r, cid in matches)
            self._record(name, "fail", f"ambiguous call: {ids}", required)
            return None
        if occurrence is not None:
            # Reports group by model. A stable sort keeps parallel calls in reply order.
            matches.sort(key=lambda pair: pair[0].run_index or 0)
        issued, cid = matches[(occurrence or 1) - 1]
        if interrupted and self._has_matching_computing_call(
            tool, call_id, model, None if occurrence is None else issued
        ):
            self._record(
                name,
                "unassessed",
                "a matching computed step was still running when the run was interrupted",
                required,
            )
            return None
        return name, issued, cid

    def assert_model_received(
        self,
        pattern: str | re.Pattern[str],
        *,
        role: str | None = None,
        request: int | None = None,
        model: ScriptedModel | int | None = None,
        before_call: str | None = None,
        args: dict[str, Any] | None = None,
        call_id: str | None = None,
        occurrence: int | None = None,
        required: bool = True,
    ) -> ProbeResult:
        """Some message sent to the scripted model matches *pattern* (a
        case-insensitive substring, or a compiled regex). ``role`` limits the search
        to ``"user"``, ``"assistant"``, ``"tool"`` or ``"system"`` messages.

        ``request=N`` selects the Nth request started in this run (1-based).
        ``model`` limits the search and numbering to one scripted model or its
        1-based report number. Use ``before_call`` with a tool name and optional
        exact ``args``, or ``call_id`` alone, to check the request that issued a call.
        ``occurrence=N`` selects the Nth call matching the name and, if supplied,
        the exact ``args`` (1-based).

        Unassessed (not passed) when the run ended before the model could have
        received it; fails when later requests happened without it."""
        requests = self._model_requests()
        shown = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
        name = f"model received {shown!r}" + (f" in a {role} message" if role else "")
        if model is not None:
            if isinstance(model, ScriptedModel):
                if model._order.owner is not self._model_owner:
                    raise ProbeError("unknown scripted model for this run")
                model = model._id
            if (
                isinstance(model, bool)
                or not isinstance(model, int)
                or not 1 <= model <= self.scripted_models
            ):
                raise ProbeError("unknown scripted model for this run")
            requests = [r for r in requests if r.model == model]
            name += f" on model {model}"
        by_call = any(x is not None for x in (before_call, args, call_id, occurrence))
        if by_call:
            if request is not None:
                raise ProbeError("pass request or a call selector, not both")
            selected = self._select_scripted_call(
                requests,
                name + " before ",
                before_call,
                args,
                call_id,
                occurrence,
                required,
                model=model,
            )
            if selected is None:
                return self
            name, issued, cid = selected
            requests = [issued]
        elif request is not None:
            if isinstance(request, bool) or not isinstance(request, int) or request < 1:
                raise ProbeError("request must be a positive integer")
            name += f" in request {request}"
            if request > len(requests):
                interrupted = self.still_running or self.cancelled or self.cancel_requested
                status = "unassessed" if interrupted else "fail"
                self._record(name, status, f"observed {len(requests)} model request(s)", required)
                return self
            # Reports group by model. Only a single model's records are already
            # in start order, and its index can span several runs.
            if model is None:
                requests.sort(key=lambda r: r.run_index or 0)
            requests = [requests[request - 1]]
        for position, r in enumerate(requests, start=request or 1):
            for m in r.messages:
                if role is not None and m["role"] != role:
                    continue
                text = m["content"] or ""
                hit = (
                    pattern.search(text) is not None
                    if isinstance(pattern, re.Pattern)
                    else pattern.lower() in text.lower()
                )
                if hit:
                    if by_call:
                        where = f"run request {r.run_index} (call {cid})"
                    elif model is not None:
                        where = f"model {model} request {position} (run request {r.run_index})"
                    elif request is not None:
                        where = f"run request {r.run_index}"
                    else:
                        where = f"model request {r.index}"
                    self._record(name, "pass", f"in {where} ({m['role']})", required)
                    return self
        if request is not None or by_call:
            self._record(name, "fail", "not in the selected request", required)
            return self
        why = self._ended_before_next_request(requests)
        if why is not None:
            self._record(name, "unassessed", why, required)
        else:
            self._record(name, "fail", f"not in any of {len(requests)} model request(s)", required)
        return self

    def assert_tool_result_delivered(
        self,
        tool: str | None = None,
        *,
        args: dict[str, Any] | None = None,
        call_id: str | None = None,
        occurrence: int | None = None,
        contains: str,
        required: bool = True,
    ) -> ProbeResult:
        """Check the tool result in the issuing model's very next request.

        Select a single scripted call by ID or by tool name and exact arguments.
        Use ``occurrence=N`` for the Nth name and arguments match (1-based).
        Require exactly one result for that ID and a non-empty, case-insensitive substring.
        Delivery is unassessed if there is no next request or another model
        returned the same call ID before that request in the current run.
        Use distinct IDs across runs when retaining message history.
        """
        if not contains:
            raise ProbeError("contains must be a non-empty string")
        if call_id is None and (tool is None or args is None):
            raise ProbeError("pass call_id or both a tool name and args")

        requests = self._model_requests()
        selected = self._select_scripted_call(
            requests, "tool result delivered for ", tool, args, call_id, occurrence, required
        )
        if selected is None:
            return self
        name, issued, cid = selected
        label = f"{cid} (model {issued.model}, request {issued.index})"
        following = next(
            (r for r in requests if r.model == issued.model and r.index == issued.index + 1), None
        )
        if following is None:
            self._record(name, "unassessed", f"{label}: no next model request", required)
            return self
        if _ambiguous_result_id(requests, issued, following, cid, self._timeline):
            self._record(
                name,
                "unassessed",
                f"ambiguous result for {label}: ID reused across models",
                required,
            )
            return self
        results = [
            m["content"]
            for m in following.messages
            if m["role"] == "tool" and m["tool_call_id"] == cid
        ]
        where = f"in request {following.index}"
        if not results:
            self._record(name, "fail", f"{label}: missing tool result {where}", required)
        elif len(results) > 1:
            self._record(name, "fail", f"{label}: {len(results)} tool results {where}", required)
        elif contains.lower() not in results[0].lower():
            self._record(
                name, "fail", f"{label}: result {where} did not contain {contains!r}", required
            )
        else:
            self._record(name, "pass", f"{label}: delivered {where}", required)
        return self

    def assert_every_tool_call_answered(self, *, required: bool = True) -> ProbeResult:
        """Every tool call the scripted model returned came back to the model as a
        ``tool`` message with the same tool-call ID, in a later request.

        The model only sees tool results when the agent makes its next request, so
        a call with no later request is unassessed, not passed. On a follow-up turn, the
        tool calls the thread brings from earlier turns are checked too: the requests this
        run sent carry them, so each must carry its tool result as well. This checks
        tool-call completion only, not whether the task was done correctly."""
        requests = self._model_requests()
        name = "every tool call answered"
        issued = [
            (r, c["id"]) for r in requests if r.outcome == "served" for c in r.returned_tool_calls
        ]
        carried = self._carried_tool_calls(requests, {cid for _, cid in issued})
        if not issued and not carried:
            why = self._ended_before_next_request(requests) or "no tool calls were returned"
            self._record(name, "unassessed", f"nothing to check: {why}", required)
            return self
        missing: list[str] = []
        unobservable: list[str] = []
        for (model, cid), sent in carried.items():
            if not any(
                m["role"] == "tool" and m["tool_call_id"] == cid for x in sent for m in x.messages
            ):
                missing.append(
                    f"{cid} (from an earlier turn, in the thread sent in request {sent[0].index})"
                )
        for r, cid in issued:
            later = [x for x in requests if x.model == r.model and x.index > r.index]
            answered = any(
                m["role"] == "tool" and m["tool_call_id"] == cid for x in later for m in x.messages
            )
            if answered:
                continue
            (missing if later else unobservable).append(f"{cid} (request {r.index})")
        if missing:
            self._record(
                name,
                "fail",
                "later model requests never included a tool result for: " + ", ".join(missing),
                required,
            )
        elif unobservable or self.still_running or self.cancelled:
            why = self._ended_before_next_request(requests) or "the run ended"
            ids = ", ".join(unobservable) if unobservable else "later calls"
            self._record(name, "unassessed", f"{ids}: {why}", required)
        else:
            self._record(
                name, "pass", f"{len(issued) + len(carried)} tool call(s) answered", required
            )
        return self

    @staticmethod
    def _carried_tool_calls(
        requests: list[ModelCallRecord], issued: set[str]
    ) -> dict[tuple[int, str], list[ModelCallRecord]]:
        """Tool calls from earlier turns that this run's requests carry in their history
        (an assistant message's tool-call IDs that no request of this run returned),
        with the requests that carried each one, in order."""
        carried: dict[tuple[int, str], list[ModelCallRecord]] = {}
        for x in requests:
            for m in x.messages:
                if m["role"] != "assistant":
                    continue
                for cid in m.get("tool_call_ids") or ():
                    if cid not in issued:
                        sent = carried.setdefault((x.model, cid), [])
                        if not sent or sent[-1] is not x:
                            sent.append(x)
        return carried

    def assert_scenarios_exercised(self) -> ProbeResult:
        """Every required scenario fired (also enforced when the probe closes)."""
        missing = [s for s in self.scenarios if s.required and s.status != "exercised"]
        if missing:
            self._record(
                "required scenarios exercised",
                "fail",
                "; ".join(_scenario_problem(s, self.known_tools, self.calls) for s in missing),
                True,
            )
        else:
            self._record("required scenarios exercised", "pass", "all fired", True)
        return self

    # ---- gate --------------------------------------------------------------------

    def gate(self) -> GateReport:
        """Pass only if every required scenario was exercised and every required
        assertion passed. Unassessed, error and missing evidence never pass."""
        report = _gate(
            self.scenarios, self.assertions, self.known_tools, self.calls, self.model_problems
        )

        report.failures = [self._redactor.text(f) for f in report.failures]
        return report

    # ---- presentation ----------------------------------------------------------

    def narrative(self) -> str:
        """What happened, in a few plain sentences built from the call log (never from a
        model): what each tool did, in order, what the scripted model was asked and
        what was injected there, how the run ended, scenarios that never fired, and
        the checks that didn't pass. Retries and fallbacks are heuristics over the call
        log and are labelled as inferred. Redacted like the rest of the report.
        ``summary()`` starts with it."""
        out: list[str] = []
        calls = sorted(self.calls, key=lambda c: c.index)
        # Runs of calls to one tool with the same outcome, in start order. A call that
        # started before the previous one finished overlapped it: those are joined with
        # "at the same time", never "then" (as retries and fallbacks never pair them).
        groups: list[dict[str, Any]] = []
        for c in calls:
            what = _call_outcome(c)
            last = groups[-1]["last"] if groups else None
            overlaps = last is not None and (
                last.completed_seq is None or last.completed_seq > c.started_seq
            )
            if groups and groups[-1]["tool"] == c.tool and groups[-1]["what"] == what:
                group = groups[-1]
                group["times"] += 1
                group["overlapped"] = group["overlapped"] or overlaps
                group["last"] = c
            else:
                groups.append(
                    {
                        "tool": c.tool,
                        "what": what,
                        "times": 1,
                        "overlapped": False,
                        "last": c,
                        "joins_at_once": overlaps,
                    }
                )
        if groups:
            text = ""
            for i, group in enumerate(groups):
                did, note = group["what"]
                n = group["times"]
                times = (
                    "" if n == 1 else f" {n} times" + ("" if group["overlapped"] else " in a row")
                )
                if i:
                    text += " and, at the same time, " if group["joins_at_once"] else ", then "
                text += f"{group['tool']} {did}{times}" + (f" ({note})" if note else "")
            out.append(text + ".")  # tool names stay as written
        else:
            out.append("The agent called no tools.")
        # Retries and fallbacks are read off the order of calls, not observed: say so.
        if self.retries:
            retried = _and_list([f"{t} {_times(n)}" for t, n in self.retries.items()])
            out.append(f"Inferred from the call log: the agent retried {retried}.")
        for broken, next_tool in dict.fromkeys(self.fallbacks):
            out.append(
                f"Inferred from the call log: after {broken} failed, "
                f"the agent fell back to {next_tool}."
            )
        if self.model_calls:
            out.append(self._model_sentence())
        out.append(self._ending_sentence(bool(calls)))
        # Gate failures that aren't checks or scenarios: unusable evidence, unused steps.
        for tool in dict.fromkeys(c.tool for c in calls if c.unsupported):
            out.append(
                f"A call to {tool} can't count as evidence: it returned a lazy iterator "
                "(a generator, map(), a file, ...)."
            )
        unused = [p for p in self.model_problems if " unused: " in p or " delivered " in p]
        if unused:
            steps = "step was" if len(unused) == 1 else "steps were"
            out.append(f"{len(unused)} scripted model {steps} never fully used.")
        for scenario in self.scenarios:
            if scenario.required and scenario.status != "exercised":
                fired = "never fired" if scenario.injected == 0 else "only partly fired"
                out.append(
                    f'The scenario "{scenario.description}" {fired} '
                    f"({scenario.tool_calls} call(s) to {scenario.tool})."
                )
        # Assertion names state the expectation ("answer does not contain 'x'"), so
        # they are quoted as the check's name, never run into a sentence as a claim.
        by_status: dict[str, dict[str, None]] = {}  # a check run twice is named once
        for a in self.assertions:
            if a.required and a.status != "pass":
                by_status.setdefault(a.status, {})[f'"{a.name}"'] = None
        for status, found in by_status.items():
            names = list(found)
            noun = "The check" if len(names) == 1 else "The checks"
            verb = _STATUS_WORDS.get(status, f"ended as {status}")
            out.append(f"{noun} {_and_list(names)} {verb}.")
        return _capped(self._redactor.text("\n".join(out)))

    def _model_sentence(self) -> str:
        """How often the scripted model was asked, and which requests got an injected
        fault or were rejected, grouped by kind in the order they first happened."""
        counts: dict[tuple[str, str], int] = {}
        for r in self.model_calls:
            if r.outcome == "served":
                continue
            key = ("fault", r.fault or "") if r.outcome == "injected" else ("rejected", r.outcome)
            counts[key] = counts.get(key, 0) + 1
        phrases = []
        for i, ((kind, what), n) in enumerate(counts.items()):
            if kind == "fault":
                one, many = _MODEL_FAULT_WORDS.get(what, (f"got a {what}", f"got a {what}"))
                did = f"{one if n == 1 else many} (injected)"
            else:
                why = _REJECTED_WORDS.get(what, what)
                did = f"{'was' if n == 1 else 'were'} rejected ({why})"
            phrases.append(f"{n} of those requests {did}" if i == 0 else f"{n} {did}")
        models = sorted({r.model for r in self.model_calls})
        if len(models) == 1:
            text = f"The model was asked {_times(len(self.model_calls))}"
        else:
            each = ", ".join(
                f"model {m}: {sum(1 for r in self.model_calls if r.model == m)}" for m in models
            )
            text = (
                f"The {len(models)} scripted models were asked "
                f"{len(self.model_calls)} times in all ({each})"
            )
        return text + (f"; {_and_list(phrases)}." if phrases else ".")

    def _ending_sentence(self, called_tools: bool) -> str:
        """How the run ended: still running, cancelled, raised, or the answer."""
        deadline = (
            "its deadline"
            if self.deadline_seconds is None
            else f"its {self.deadline_seconds:g}s deadline"
        )
        if self.still_running:
            requested = ", even after cancellation was requested" if self.cancel_requested else ""
            return f"The agent was still running at {deadline}{requested}, so there is no answer."
        if self.cancelled:
            if self.deadline_exceeded:
                return f"The agent was cancelled at {deadline}, so there is no answer."
            return "The agent's run was cancelled before it finished, so there is no answer."
        if self.exception is not None:
            return f"The run ended with {self._exception_preview()}."
        shown = self._shown_answer()
        if shown is None:
            return "The agent returned no answer."
        then = "Then the agent" if called_tools else "The agent"
        if self._redactor.enabled and isinstance(self.raw_output, _BINARY):
            return f"{then} answered with binary data: {shown}"  # type and size, unquoted
        return f"{then} answered: {_short(shown, _MATCH_PREVIEW, redactor=self._redactor)}"

    def summary(self) -> str:
        lines = ["What happened", *("  " + ln for ln in self.narrative().splitlines()), "Observed"]
        if self.exception is not None:
            lines.append(f"  agent raised {self._exception_preview()}")
        lines.append(f"  final answer: {self._answer_preview()}")
        timing = f"  elapsed: {self.elapsed_ms / 1000:.2f}s"
        if self.deadline_exceeded:
            timing += f" (deadline {self.deadline_seconds:g}s exceeded"
            if self.still_running:
                timing += ", agent still running"
                if self.cancel_requested:
                    timing += " after cancellation was requested"
            elif self.cancelled:
                timing += ", agent cancelled"
            timing += ")"
        lines.append(timing)
        if not self.calls:
            lines.append("  tool calls: none")
        for c in sorted(self.calls, key=lambda c: c.index):
            if c.status == "pending":
                what = "IN FLIGHT (no result yet)"
            elif c.outcome == "returned":
                what = f"returned {c.value}"
            else:
                what = f"raised {c.exception_type}: {c.exception_message}"
            fault = f"  [injected: {c.fault}]" if c.injected else ""
            if c.unsupported:
                fault += "  [UNSUPPORTED: not evidence, see gate]"
            lines.append(f"  {c.index}. {c.tool}({_call_args(c)}) {what}{fault}{_trace_ids(c)}")
        lines.append("  scenarios:")
        for s in self.scenarios:
            req = "required" if s.required else "optional"
            planned = "open-ended" if s.planned is None else str(s.planned)
            lines.append(
                f"    [{s.status}] {s.description} ({req}; injected {s.injected}/{planned}, "
                f"{s.tool_calls} call(s) to {s.tool})"
            )
        if self.scripted_models:
            lines.append("  model calls:" if self.model_calls else "  model calls: none")
            for r in self.model_calls:
                if r.outcome == "served":
                    what = f"served step {r.step}: {r.step_description}"
                elif r.outcome == "injected":
                    what = f"injected {r.provider} {r.fault}"
                    if r.retry_after is not None:
                        what += f" (retry_after={r.retry_after:g}s)"
                else:
                    what = f"REJECTED ({r.outcome}): {r.detail}"
                lines.append(f"    model {r.model}, request {r.index}: {what}")
            for problem in self.model_problems:
                lines.append(f"    problem: {problem}")
        lines.append("Asserted")
        if not self.assertions:
            lines.append("  (no assertions yet)")
        for a in self.assertions:
            lines.append(f"  [{a.status}] {a.name}: {a.message}")
        lines.append("Inferred (heuristics over the call log)")
        lines.append(f"  retries: {self.retries or 'none'}")
        lines.append(f"  fallbacks: {self.fallbacks or 'none'}")
        return self._redactor.text("\n".join(lines))

    def __str__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (``json.dumps`` always works). Non-JSON values
        are converted as described in :func:`_jsonable`; caller objects are not
        modified."""
        data = self._redactor.value(
            {
                "schema_version": SCHEMA_VERSION,
                "narrative": self.narrative(),
                "input": _jsonable(self.input, redactor=self._redactor),
                "observed": {
                    "answer": self._shown_answer(),
                    "exception": None
                    if self.exception is None
                    else {
                        "type": type(self.exception).__name__,
                        "message": _exc_text(self.exception),
                    },
                    "elapsed_ms": round(self.elapsed_ms, 2),
                    "deadline_seconds": self.deadline_seconds,
                    "deadline_exceeded": self.deadline_exceeded,
                    "still_running": self.still_running,
                    "cancel_requested": self.cancel_requested,
                    "cancelled": self.cancelled,
                    "calls": [c.to_dict() for c in sorted(self.calls, key=lambda c: c.index)],
                    "scenarios": [dataclasses.asdict(s) for s in self.scenarios],
                    "model_calls": [r.to_dict() for r in self.model_calls],
                    "model_problems": list(self.model_problems),
                },
                "asserted": [dataclasses.asdict(a) for a in self.assertions],
                "inferred": {
                    "rule": "retry = same tool called next after it had raised; "
                    "fallback = different tool called next after a tool had raised; "
                    "calls that overlapped in time are never paired",
                    "retries": self.retries,
                    "fallbacks": [list(f) for f in self.fallbacks],
                },
                "gate": dataclasses.asdict(self.gate()),
            }
        )

        assert isinstance(data, dict)
        return data


def _gate(
    scenarios: list[ScenarioEvidence],
    assertions: list[AssertionRecord],
    known_tools: list[str],
    calls: list[CallRecord],
    model_problems: Sequence[str] = (),
) -> GateReport:
    failures: list[str] = list(model_problems)
    for c in calls:
        if c.unsupported and not c.after_probe_end:
            failures.append(f"call {c.index} to {c.tool!r} {c.unsupported}")
    req_s = [s for s in scenarios if s.required]
    for s in req_s:
        if s.status != "exercised":
            failures.append(_scenario_problem(s, known_tools, calls))
    req_a = [a for a in assertions if a.required]
    for a in req_a:
        if a.status != "pass":
            failures.append(f"assertion {a.name!r} is {a.status}: {a.message}")
    return GateReport(
        passed=not failures,
        failures=failures,
        scenarios_exercised=sum(1 for s in req_s if s.status == "exercised"),
        scenarios_required=len(req_s),
        assertions_passed=sum(1 for a in req_a if a.status == "pass"),
        assertions_required=len(req_a),
    )


def _call_args(c: CallRecord) -> str:
    """Render the frozen argument snapshot (never the live objects)."""

    def show(v: Any) -> str:
        if isinstance(v, dict) and set(v) == {"type", "repr"}:
            return str(v["repr"])[:40]
        return _short(v, 40)

    parts = [show(a) for a in c.args] + [f"{k}={show(v)}" for k, v in c.kwargs.items()]
    return ", ".join(parts)


def _scenario_problem(s: ScenarioEvidence, known_tools: list[str], calls: list[CallRecord]) -> str:
    if s.tool not in known_tools:
        return (
            f"scenario {s.description!r} not exercised: no wrapped tool is named {s.tool!r} "
            f"(wrapped: {', '.join(known_tools) or 'none'})"
        )
    if not s.boundary_reached:
        called = sorted({c.tool for c in calls if not c.after_probe_end})
        return (
            f"scenario {s.description!r} not exercised: the agent never called {s.tool!r} "
            f"(tools called: {', '.join(called) or 'none'}). It may have bypassed the tool "
            "or used a cached answer."
        )
    planned = "?" if s.planned is None else s.planned
    return (
        f"scenario {s.description!r} {s.status.replace('_', ' ')}: "
        f"{s.injected} of {planned} faults fired across {s.tool_calls} call(s)"
    )


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


class _NoInput:
    """The default for ``run``/``arun``'s *input*: no input was given.

    Distinct from ``None``, which is passed to the agent like any other input.
    """

    _instance: _NoInput | None = None

    def __new__(cls) -> _NoInput:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "<no input>"

    def __reduce__(self) -> str:
        return "_NO_INPUT"


_NO_INPUT: Any = _NoInput()


def _agent_call_args(
    call: Callable[..., Any], input: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, ...]:
    """The positional arguments for one agent call.

    An omitted *input* adds nothing; any given input, ``None`` included, is the
    first argument. One compatibility case remains from before 1.8, when an
    explicit ``None`` was dropped: if the signature proves that the call can't
    bind with ``None`` but can bind without it (a zero-argument agent called as
    ``p.run(agent, None)``), ``None`` is still dropped, with a
    ``DeprecationWarning``. If the signature can't be inspected, ``None`` is
    passed. The agent is never called to find out.
    """
    if input is _NO_INPUT:
        return args
    if input is None:
        try:
            sig = inspect.signature(call)
        except (TypeError, ValueError):
            return (None, *args)
        try:
            sig.bind(None, *args, **kwargs)
        except TypeError:
            try:
                sig.bind(*args, **kwargs)
            except TypeError:
                pass  # binds neither way: pass None and let the call report it
            else:
                warnings.warn(
                    "run()/arun() was given input=None for an agent that takes no input; "
                    "None is dropped for now, but from 2.0 it will be passed to the agent. "
                    "Omit the input instead: p.run(agent)",
                    DeprecationWarning,
                    stacklevel=3,  # the p.run(...) call (from arun, the awaiting task)
                )
                return args
    return (input, *args)


class Probe:
    """Wraps tools, holds scenario rules and the call log, and enforces the gate.

    Use :func:`agentprobe.testing.probe` (or ``Probe()``) as a context manager.
    """

    def __init__(
        self,
        *,
        enforce: bool = True,
        redact: bool = True,
        redact_keys: Sequence[str] = (),
        redact_patterns: Sequence[RedactionPattern] = (),
    ) -> None:
        self._redactor = Redactor(redact, redact_keys, patterns=redact_patterns)
        #: (call-log length, {scripted model id: request count}) at the end of the
        #: last result; the next run's evidence starts here.
        self._evidence_mark: tuple[int, dict[int, int]] = (0, {})
        self._running = False  # a run is in progress (runs may not overlap)
        self._lock = threading.RLock()
        self._rules: list[_Rule] = []
        self._calls: list[CallRecord] = []
        self._late_calls: list[CallRecord] = []
        self._per_tool: dict[str, int] = {}
        self._signatures: dict[str, inspect.Signature | None] = {}
        self._known_tools: list[str] = []
        #: For each name given out by ``wrap()``: the tool wrapped under it, so a second,
        #: distinct tool with the same name is rejected instead of sharing its rules.
        self._wrapped_by_name: dict[str, Any] = {}
        self._next_index = 0
        self._seq = 0
        self._active = False
        self._closed = False
        self._enforce = enforce
        self._results: list[ProbeResult] = []
        self._models: list[ScriptedModel] = []
        self._request_order = _RequestOrder()
        #: For each run whose agent outlived its deadline: a check for "has it finished?".
        #: The interceptor keeps refusing that work's model and tool calls until it has.
        self._stragglers: list[Callable[[], bool]] = []

    # ---- lifecycle --------------------------------------------------------------

    def __enter__(self) -> Probe:
        if self._closed:
            raise ProbeError("a probe cannot be reused after it has closed")
        self._active = True
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
        if exc_type is None and self._enforce:
            report = self.gate()
            if not report.passed:
                raise ProbeGateError(str(report))

    async def __aenter__(self) -> Probe:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.__exit__(exc_type, exc, tb)

    def close(self) -> None:
        """Stop injecting. Calls that start later pass straight through and are
        recorded in :attr:`late_calls`, never as evidence."""
        with self._lock:
            self._active = False
            self._closed = True
            models = list(self._models)
        for m in models:
            m._close()

    @property
    def active(self) -> bool:
        return self._active

    @property
    def calls(self) -> list[CallRecord]:
        """Snapshot of calls that started while the probe was active, in
        invocation order. Pending calls are included."""
        with self._lock:
            return [_snapshot(c) for c in self._calls]

    @property
    def late_calls(self) -> list[CallRecord]:
        with self._lock:
            return [_snapshot(c) for c in self._late_calls]

    # ---- scenarios ---------------------------------------------------------------

    def on(self, tool: Any) -> ToolScenarios:
        """Declare scenarios for *tool* (its name, or the tool object itself)."""
        return ToolScenarios(self, _tool_name(tool))

    def _add_rule(
        self,
        tool: str,
        description: str,
        required: bool,
        planned: int | None,
        decide: Callable[[int], _Action | None],
        *,
        consumes_every_call: bool,
    ) -> None:
        with self._lock:
            if self._closed:
                raise ProbeError("cannot add scenarios to a closed probe")
            blocker = next(
                (r for r in self._rules if r.tool == tool and r.consumes_every_call), None
            )
            if blocker is not None:
                raise ProbeError(
                    f"scenario {description!r} can never run: the earlier scenario "
                    f"{blocker.description!r} applies to every call to {tool!r}. "
                    "Declare it after the other scenarios for this tool."
                )
            self._rules.append(
                _Rule(
                    len(self._rules) + 1,
                    tool,
                    description,
                    required,
                    planned,
                    decide,
                    consumes_every_call,
                )
            )

    def scenarios(self) -> list[ScenarioEvidence]:
        with self._lock:
            return [_evidence(r, self._per_tool.get(r.tool, 0)) for r in self._rules]

    # ---- scripted models ---------------------------------------------------------

    def model(
        self, *steps: Step, max_calls: int | None = None, allow_unused: bool = False
    ) -> ScriptedModel:
        """A scripted model for this probe: each request gets the next step.

        Give it to your agent with ``.langchain()`` (a LangChain chat model) or
        ``.serve()`` (a local OpenAI Chat Completions endpoint). ``max_calls`` caps
        the requests served; ``script.repeat(...)`` without ``times`` requires it.

        The gate fails if a request is rejected (budget, exhausted script, overlap,
        unsupported) or, unless ``allow_unused=True``, if a step is never used.
        A script tests your agent's control flow, not model intelligence.
        """
        with self._lock:
            if self._closed:
                raise ProbeError("cannot add a scripted model to a closed probe")
            if not self._active:
                # Outside the block nothing would check it: requests would be served
                # and no gate would run, so a test could pass on an unchecked script.
                raise ProbeError(
                    "this probe has not been entered; create scripted models inside "
                    "`with probe() as p:` so their requests are checked by the gate"
                )
            m = ScriptedModel(
                tuple(steps),
                max_calls=max_calls,
                allow_unused=allow_unused,
                model_id=len(self._models) + 1,
                order=self._request_order,
                redactor=self._redactor,
            )
            self._models.append(m)
            return m

    def _model_problems(self) -> list[str]:
        with self._lock:
            models = list(self._models)
        return [p for m in models for p in m.problems()]

    # ---- wrapping ------------------------------------------------------------------

    def wrap(self, tools: Any) -> Any:
        """Return probed copies of *tools*. Accepts a single tool, a list/tuple, or a
        ``{name: callable}`` dict. Supports plain sync/async functions and LangChain
        ``BaseTool``s. The originals are never modified.

        Rules and assertions find a tool by its name, so each name must belong to
        one tool per probe. A function's name is its dict key, else its
        ``__name__``; a LangChain tool's name is always its own ``name`` (the one
        the model sees), even in a dict. Two different tools with the same name
        (tools from one factory, lambdas) raise ``ProbeError``: name functions
        with a dict, and rename LangChain tools before wrapping
        (``tool.model_copy(update={"name": ...})``). Wrapping the same tool again
        is fine and shares its rules and call counts. The whole call is checked
        before anything is wrapped, so a rejected call changes nothing."""
        if isinstance(tools, dict):
            items = [(t, name) for name, t in tools.items()]
        elif isinstance(tools, (list, tuple)):
            items = [(t, None) for t in tools]
        else:
            items = [(tools, None)]
        with self._lock:
            # Validate everything first, then wrap: no partial registration on error.
            names = [self._wrap_name(t, name) for t, name in items]
            self._check_names(names, [t for t, _ in items])
            for resolved, (tool, _) in zip(names, items):
                self._wrapped_by_name.setdefault(resolved, _identity(tool))
            wrapped = [self._wrap_one(t, name) for t, name in items]
        if isinstance(tools, dict):
            return dict(zip(tools, wrapped))
        if isinstance(tools, (list, tuple)):
            return type(tools)(wrapped) if isinstance(tools, tuple) else wrapped
        return wrapped[0]

    @staticmethod
    def _wrap_name(tool: Any, name: str | None) -> str:
        """The name *tool* is wrapped under; raises ``ProbeError`` if it can't be wrapped."""
        if _is_langchain_tool(tool):
            return str(tool.name)
        if callable(tool):
            tool_name = name or getattr(tool, "__name__", None)
            if not tool_name:
                raise ProbeError(
                    f"cannot determine a name for {_label(tool)}; pass a dict {{name: tool}}"
                )
            return str(tool_name)
        raise ProbeError(
            f"don't know how to wrap {type(tool).__name__}; pass a function or a LangChain tool"
        )

    def _check_names(self, names: list[str], tools: list[Any]) -> None:
        """Raise if a name would belong to two different tools in this probe."""
        seen: dict[str, Any] = dict(self._wrapped_by_name)
        for name, tool in zip(names, tools):
            ident = _identity(tool)
            if name not in seen:
                seen[name] = ident
            elif not _same_identity(seen[name], ident):
                problem = (
                    f"two different tools are both named {name!r} in this probe, so "
                    "their rules, call counts and assertions would be mixed up; "
                )
                if _is_langchain_tool(tool):
                    # A dict key doesn't rename a LangChain tool: the model calls it
                    # by its own name, so the copy itself has to be renamed.
                    raise ProbeError(
                        problem + "a LangChain tool keeps its own name (the one the "
                        "model sees), even under a dict key, so rename a copy before "
                        "wrapping, e.g. "
                        f"p.wrap([first, second.model_copy(update={{'name': '{name}_2'}})])"
                    )
                raise ProbeError(
                    problem + "give each its own name with a dict, e.g. "
                    f"p.wrap({{'{name}_a': first, '{name}_b': second}})"
                )

    def _register(self, name: str, tool: Any = None) -> None:
        sig = _signature_of(tool) if tool is not None else None
        with self._lock:
            if name not in self._known_tools:
                self._known_tools.append(name)
                self._signatures[name] = sig
            elif self._signatures.get(name) != sig:
                self._signatures[name] = None  # two tools share a name: don't guess

    def _wrap_one(self, tool: Any, name: str | None = None) -> Any:
        tool_name = self._wrap_name(tool, name)  # raises for what can't be wrapped
        if _is_langchain_tool(tool):
            return self._wrap_langchain(tool)
        self._register(tool_name, tool)
        return self._wrap_callable(tool, tool_name)

    def _wrap_callable(self, fn: Callable[..., Any], name: str) -> Callable[..., Any]:
        if _is_async_callable(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await self._acall(name, fn, args, kwargs, key=None)

            return async_wrapper

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return self._call(name, fn, args, kwargs, key=None)

        return wrapper

    def _wrap_langchain(self, tool: Any) -> Any:
        self._register(tool.name, tool)
        clone = tool.model_copy()
        self._instrument_langchain(clone)
        return clone

    def _instrument_langchain(
        self,
        target: Any,
        *,
        stub: Callable[[], Any] | None = None,
        resolve: Callable[[str], tuple[str, Probe | None, Callable[[], Any] | None]] | None = None,
    ) -> Callable[[], None]:
        """Route *target*'s calls through a probe, in place, and return a function that
        undoes it. ``stub`` replaces the tool's own code (it never runs).

        ``resolve(name)`` (used by the interceptor) decides each call when it happens:
        ``("route", probe, stub)`` sends it through *probe* (with *stub*, or the real
        code when None); ``("original", None, None)`` runs the tool unchanged; it raises
        to refuse the call."""
        from langchain_core.tools import BaseTool, StructuredTool

        name = target.name
        key = id(target)  # identity of this wrapped tool, for delegation detection
        adapt = _artifact_adapter(target)
        saved = {
            attr: (attr in target.__dict__, target.__dict__.get(attr))
            for attr in ("_run", "_arun", "func", "coroutine", _WRAPPED_MARK)
        }
        object.__setattr__(target, _WRAPPED_MARK, key)
        # The wrappers below copy names but not ``__dict__`` (``updated=()``): a tool's
        # function can be a class (``@tool`` on a pydantic model), and copying its
        # ``__dict__`` would put pydantic's lazy ``__signature__`` descriptor on the
        # wrapper, which breaks LangChain's ``inspect.signature()`` call.

        def decide() -> tuple[Probe | None, Callable[[], Any] | None]:
            """(probe, stub) for this call; (None, None) to run the original."""
            if resolve is None:
                return self, stub
            action, probe, stub_value = resolve(name)
            if action != "route" or probe is None:
                return None, None
            return probe, stub_value

        def run_sync(
            real: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> Any:
            if key in _ACTIVE_WRAPPERS.get():
                return real(*args, **kwargs)  # same tool delegating to itself
            probe, stub_value = decide()
            if probe is None:
                return real(*args, **kwargs)
            if stub_value is not None:

                def fn(*a: Any, **k: Any) -> Any:
                    value = stub_value()
                    return value if adapt is None else adapt(value)

                return probe._call(name, fn, args, kwargs, key=key, adapt=adapt)
            return probe._call(name, real, args, kwargs, key=key, adapt=adapt)

        async def run_async(
            real: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
        ) -> Any:
            if key in _ACTIVE_WRAPPERS.get():
                return await real(*args, **kwargs)
            probe, stub_value = decide()
            if probe is None:
                return await real(*args, **kwargs)
            if stub_value is not None:

                async def fn(*a: Any, **k: Any) -> Any:
                    value = stub_value()
                    return value if adapt is None else adapt(value)

                return await probe._acall(name, fn, args, kwargs, key=key, adapt=adapt)
            return await probe._acall(name, real, args, kwargs, key=key, adapt=adapt)

        inner_run = target._run

        @functools.wraps(inner_run, updated=())
        def run(*args: Any, **kwargs: Any) -> Any:
            return run_sync(inner_run, args, kwargs)

        object.__setattr__(target, "_run", run)

        has_own_async = (
            getattr(target, "coroutine", None) is not None
            if isinstance(target, StructuredTool)
            else type(target)._arun is not BaseTool._arun
        )
        if has_own_async:
            inner_arun = target._arun

            @functools.wraps(inner_arun, updated=())
            async def arun(*args: Any, **kwargs: Any) -> Any:
                return await run_async(inner_arun, args, kwargs)

            object.__setattr__(target, "_arun", arun)

        # Some frameworks call a tool's underlying function directly (``tool.func``
        # or ``tool.coroutine``) instead of ``invoke``/``_run``. Wrap those too, so
        # such calls are recorded, get their faults and are stubbed. ``_run``/``_arun``
        # call them under the same key, which the guard above passes straight through.
        inner_func = getattr(target, "func", None)
        if callable(inner_func):

            @functools.wraps(inner_func, updated=())
            def func(*args: Any, **kwargs: Any) -> Any:
                return run_sync(inner_func, args, kwargs)

            object.__setattr__(target, "func", func)
        inner_coroutine = getattr(target, "coroutine", None)
        if callable(inner_coroutine):

            @functools.wraps(inner_coroutine, updated=())
            async def coroutine(*args: Any, **kwargs: Any) -> Any:
                return await run_async(inner_coroutine, args, kwargs)

            object.__setattr__(target, "coroutine", coroutine)

        def undo() -> None:
            for attr, (had, value) in saved.items():
                if had:
                    object.__setattr__(target, attr, value)
                else:
                    target.__dict__.pop(attr, None)

        return undo

    def intercept(
        self,
        model: Any = None,
        *,
        tools: str = "probe",
        stub_result: Any = "AgentProbe stub result",
    ) -> contextlib.AbstractContextManager[None]:
        """Experimental (may change in any release): route LangChain chat models, the
        OpenAI SDK's chat completions and Responses API, the Anthropic SDK's
        ``messages``, and LangChain tools through the probe for the duration of a
        ``with`` block, without passing anything into the app. One block at a time per
        process.

        ``model`` is a :meth:`model` (or a sweep policy); every chat-model request is
        served from it. ``tools="probe"`` records each tool call and applies
        :meth:`on` scenarios (the real tool runs otherwise); ``"stub"`` never runs the
        real tool and returns ``stub_result``; ``"off"`` leaves tools alone. Tools are
        LangChain tool instances alive when the block starts or created during it,
        through every entry point, including ``tool.func()`` called directly. A
        reference to a tool's function taken before the block isn't covered.

        Work started from the block that outlives it (a run past its :meth:`run`
        deadline, or a thread, thread-pool job or asyncio task the agent left running)
        has its later model and tool calls refused with ``InterceptClosedError``; the
        patches stay installed, passing all other calls to the original code, until all
        of that work has finished."""
        from agentprobe._intercept import intercept

        return intercept(self, model, tools=tools, stub_result=stub_result)

    # ---- the call path -------------------------------------------------------------

    def _report_args(self, args: tuple[Any, ...], sig: inspect.Signature | None) -> list[Any]:
        names = (
            []
            if sig is None
            else [
                p.name
                for p in sig.parameters.values()
                if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
            ]
        )
        return [
            self._redactor.marker(v)
            if i < len(names) and self._redactor.sensitive(names[i], v)
            else _jsonable(v, redactor=self._redactor)
            for i, v in enumerate(args)
        ]

    def _begin(
        self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any], *, langchain: bool
    ) -> tuple[CallRecord, _Action | None]:
        """Record the call at entry (pending) and decide its fault, atomically."""
        # LangChain adds its own arguments to a tool's call. In a plain function's call the
        # same names are the caller's.
        public_kwargs = _public_kwargs(kwargs) if langchain else dict(kwargs)
        exact_args = tuple(_exact_or_opaque(v) for v in args)
        exact_kwargs = {k: _exact_or_opaque(v) for k, v in public_kwargs.items()}
        with self._lock:
            sig = self._signatures.get(name)
            self._seq += 1
            if not self._active:
                rec = CallRecord(
                    index=len(self._late_calls) + 1,
                    tool=name,
                    tool_call_index=0,
                    args=self._report_args(args, sig),
                    kwargs=_jsonable(public_kwargs, redactor=self._redactor),
                    raw_args=tuple(args),
                    raw_kwargs=dict(public_kwargs),
                    exact_args=exact_args,
                    exact_kwargs=exact_kwargs,
                    signature=sig,
                    started_seq=self._seq,
                    after_probe_end=True,
                    _tool_call_id=_TOOL_CALL_ID.get(),
                )
                self._late_calls.append(rec)
                return rec, None
            self._next_index += 1
            n = self._per_tool.get(name, 0) + 1
            self._per_tool[name] = n
            action: _Action | None = None
            rule_hit: _Rule | None = None
            for rule in self._rules:
                if rule.tool != name:
                    continue
                rule.offered += 1
                if (a := rule.decide(rule.offered)) is not None:
                    action, rule_hit = a, rule
                    rule.injected += 1
                    a.rule_id, a.injection = rule.rule_id, rule.injected
                    break
            rec = CallRecord(
                index=self._next_index,
                tool=name,
                tool_call_index=n,
                args=self._report_args(args, sig),
                kwargs=_jsonable(public_kwargs, redactor=self._redactor),
                raw_args=tuple(args),
                raw_kwargs=dict(public_kwargs),
                exact_args=exact_args,
                exact_kwargs=exact_kwargs,
                signature=sig,
                injected=action is not None,
                fault=self._redactor.text(rule_hit.description) if rule_hit else None,
                rule_id=rule_hit.rule_id if rule_hit else None,
                started_seq=self._seq,
                _tool_call_id=_TOOL_CALL_ID.get(),
                _fault_kind=action.kind if action is not None else None,
            )
            self._calls.append(rec)
            return rec, action

    def _complete(
        self,
        rec: CallRecord,
        *,
        value: Any = None,
        exc: BaseException | None = None,
        started: float,
    ) -> None:
        with self._lock:
            self._seq += 1
            rec.status = "completed"
            rec.completed_seq = self._seq
            rec.duration_ms = (time.perf_counter() - started) * 1000
            if exc is None:
                rec.outcome = "returned"
                rec.value = _short(value, redactor=self._redactor)  # binary: type, size
                # Any iterator defers work (and its errors) until it is consumed;
                # a list's iterator can't be told apart from map() or a generator.
                if isinstance(value, (collections.abc.Iterator, collections.abc.AsyncIterator)):
                    rec.unsupported = _ITERATOR_UNSUPPORTED
            else:
                rec.outcome = "raised"
                rec.exception_type = type(exc).__name__
                rec.exception_message = self._redactor.preview(_exc_text(exc), _EXCEPTION_PREVIEW)
            if not rec.after_probe_end and not self._active:
                rec.completed_after_close = True

    def _call(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        key: int | None,
        adapt: Callable[[Any], Any] | None = None,
    ) -> Any:
        rec, action = self._begin(name, args, kwargs, langchain=key is not None)
        started = time.perf_counter()
        token = _ACTIVE_WRAPPERS.set(_ACTIVE_WRAPPERS.get() | {key}) if key is not None else None
        try:
            with _tool_span(name, action) as span:
                context = span.get_span_context()
                rec.span_id = format(context.span_id, "016x")
                rec.trace_id = format(context.trace_id, "032x")
                if action is not None and action.kind == "raise":
                    assert action.exc is not None
                    raise action.exc
                if action is not None and action.kind == "return":
                    result = action.value if adapt is None else adapt(action.value)
                else:
                    if action is not None and action.kind == "delay":
                        time.sleep(action.seconds)
                    result = fn(*args, **kwargs)
        except BaseException as exc:
            self._complete(rec, exc=exc, started=started)
            raise
        else:
            self._complete(rec, value=result, started=started)
            return result
        finally:
            if token is not None:
                _ACTIVE_WRAPPERS.reset(token)

    async def _acall(
        self,
        name: str,
        fn: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        *,
        key: int | None,
        adapt: Callable[[Any], Any] | None = None,
    ) -> Any:
        rec, action = self._begin(name, args, kwargs, langchain=key is not None)
        started = time.perf_counter()
        token = _ACTIVE_WRAPPERS.set(_ACTIVE_WRAPPERS.get() | {key}) if key is not None else None
        try:
            with _tool_span(name, action) as span:
                context = span.get_span_context()
                rec.span_id = format(context.span_id, "016x")
                rec.trace_id = format(context.trace_id, "032x")
                if action is not None and action.kind == "raise":
                    assert action.exc is not None
                    raise action.exc
                if action is not None and action.kind == "return":
                    result = action.value if adapt is None else adapt(action.value)
                else:
                    if action is not None and action.kind == "delay":
                        await asyncio.sleep(action.seconds)
                    result = await fn(*args, **kwargs)
        except BaseException as exc:
            self._complete(rec, exc=exc, started=started)
            raise
        else:
            self._complete(rec, value=result, started=started)
            return result
        finally:
            if token is not None:
                _ACTIVE_WRAPPERS.reset(token)

    # ---- running the agent ---------------------------------------------------------

    def _check_runnable(self) -> None:
        if self._closed:
            raise ProbeError("this probe is closed; use a new probe for a new test")
        if not self._active:
            raise ProbeError(
                "this probe has not been entered; use `with probe() as p:` (or "
                "`async with`) and call p.run(...) inside it. Outside the block no "
                "fault is injected and nothing is checked"
            )

    def run(
        self,
        agent: Any,
        input: Any = _NO_INPUT,
        *args: Any,
        timeout: float | None = None,
        **kwargs: Any,
    ) -> ProbeResult:
        """Run a **synchronous** agent on *input* and return a :class:`ProbeResult`.

        *agent* may be a function or an object with ``invoke`` (LangChain
        runnables, compiled LangGraph graphs, AgentProbe adapters). An async agent
        is also accepted when no event loop is running in this thread; inside a
        running loop (an async test) use ``await p.arun(...)`` instead, which this
        method tells you before doing anything.

        ``p.run(agent)`` calls the agent with no input; any *input* given,
        ``None`` included, is passed as the first argument (see "How the agent
        is called" in the docs for the deprecated zero-argument fallback).

        Exceptions from the agent are captured in the result, not raised. With
        ``timeout`` the agent runs in a worker thread. Python cannot stop a
        thread, so if the agent is still running at the deadline the result is
        marked ``deadline_exceeded`` and ``still_running`` and the probe closes.
        """
        self._check_runnable()
        self._begin_run()
        try:
            call = _agent_callable(agent, prefer_async=False)
            if _loop_running() and _is_async_callable(call):
                raise ProbeError(
                    "this agent is async and an event loop is already running here; "
                    "use `await p.arun(agent, input)` instead of `p.run(...)`"
                )
            call_args = _agent_call_args(call, input, args, kwargs)

            def target() -> Any:
                res = call(*call_args, **kwargs)
                if inspect.isawaitable(res):
                    if _loop_running():
                        if inspect.iscoroutine(res):
                            res.close()  # never leave an un-awaited coroutine behind
                        raise ProbeError(
                            "the agent returned an awaitable inside a running event loop; "
                            "use `await p.arun(agent, input)`"
                        )
                    # A coroutine may return a stream: read it in the same event loop.
                    return asyncio.run(_await_and_read(res))
                if inspect.isgenerator(res):
                    return consume(res)  # read under the same deadline as the call
                if inspect.isasyncgen(res):
                    if _loop_running():
                        raise ProbeError(
                            "the agent returned an async generator inside a running event "
                            "loop; use `await p.arun(agent, input)`"
                        )
                    return asyncio.run(aconsume(res))
                return res

            mark = self._run_mark()
            start = time.perf_counter()
            output: Any = None
            error: BaseException | None = None
            still_running = deadline_exceeded = False

            if timeout is None:
                try:
                    output = target()
                except ProbeError:
                    raise
                except Exception as exc:  # noqa: BLE001 - captured for assertions
                    error = exc
            else:
                budget = _finite_number("timeout", timeout, low=0.0)
                ctx = contextvars.copy_context()
                future = start_daemon(functools.partial(ctx.run, target))
                done, _ = concurrent.futures.wait([future], timeout=budget)
                if done:
                    # The agent finished in time. Whatever it raised (including its own
                    # TimeoutError) is the agent's exception, not our deadline.
                    try:
                        output = future.result()
                    except ProbeError:
                        raise
                    except Exception as exc:  # noqa: BLE001
                        error = exc
                else:
                    deadline_exceeded = True
                    still_running = not future.done()
                    if still_running:
                        self._stragglers.append(future.done)
                        self.close()
                    else:  # finished in the tiny gap after the deadline
                        try:
                            output = future.result()
                        except Exception as exc:  # noqa: BLE001
                            error = exc
            return self._result(
                input,
                output,
                error,
                start,
                timeout,
                deadline_exceeded,
                still_running,
                cancelled=False,
                mark=mark,
            )
        finally:
            self._end_run()

    async def arun(
        self,
        agent: Any,
        input: Any = _NO_INPUT,
        *args: Any,
        timeout: float | None = None,
        cancel_grace: float = 1.0,
        **kwargs: Any,
    ) -> ProbeResult:
        """Run an agent from async code and return a :class:`ProbeResult`.

        Invoking the agent and awaiting whatever it returns (an ``async def``
        agent, ``ainvoke``, or a sync callable that returns a coroutine) happen in
        **one task under one deadline**. Sync agents run in a worker thread.

        At the deadline the probe closes **first** (so no later tool call can be
        injected or counted), then cancellation is requested and given at most
        ``cancel_grace`` seconds. The result reports ``cancel_requested`` and
        ``cancelled`` (confirmed) separately. An agent that suppresses
        cancellation, or a sync agent's thread, is reported as ``still_running``.

        If the caller awaiting ``arun()`` is itself cancelled, the probe closes,
        the agent task is cancelled with the same bounded cleanup, and the
        caller's cancellation is re-raised.
        """
        self._check_runnable()
        self._begin_run()
        try:
            call = _agent_callable(agent, prefer_async=True)
            call_args = _agent_call_args(call, input, args, kwargs)
            budget = None if timeout is None else _finite_number("timeout", timeout, low=0.0)
            grace = _finite_number("cancel_grace", cancel_grace, low=0.0)
            thread_done = threading.Event()  # set when a sync agent's thread really finishes
            # Set while no worker is reading a sync stream the agent returned (see invoke).
            stream_done = threading.Event()
            stream_done.set()
            is_async = _is_async_callable(call)

            def run_sync() -> Any:
                try:
                    res = call(*call_args, **kwargs)
                    # A sync generator is read here, in the agent's thread.
                    return consume(res) if inspect.isgenerator(res) else res
                finally:
                    thread_done.set()

            async def invoke() -> Any:
                if is_async:
                    result = call(*call_args, **kwargs)
                    thread_done.set()  # no thread involved
                else:
                    ctx = contextvars.copy_context()
                    result = await asyncio.wrap_future(
                        start_daemon(functools.partial(ctx.run, run_sync))
                    )
                while inspect.isawaitable(result):  # returned coroutines stay under the deadline
                    result = await result
                # A streamed answer is read under the same deadline.
                if inspect.isasyncgen(result):
                    return await aconsume(result)
                if inspect.isgenerator(result):
                    ctx = contextvars.copy_context()
                    stream = result

                    def read() -> Any:
                        try:
                            return consume(stream)
                        finally:
                            stream_done.set()

                    stream_done.clear()
                    return await asyncio.wrap_future(start_daemon(functools.partial(ctx.run, read)))
                return result

            mark = self._run_mark()
            start = time.perf_counter()
            task = asyncio.ensure_future(invoke())
            output: Any = None
            error: BaseException | None = None
            deadline_exceeded = still_running = cancelled = cancel_requested = False

            try:
                done, _ = await asyncio.wait({task}, timeout=budget)
            except asyncio.CancelledError:
                # The caller was cancelled: stop injecting, stop the agent, propagate.
                self.close()
                task.cancel()
                await asyncio.wait({task}, timeout=grace)
                if task.done():
                    _retrieve_quietly(task)
                else:
                    task.add_done_callback(_retrieve_quietly)
                raise

            if done:
                try:
                    output = task.result()
                except asyncio.CancelledError:
                    cancelled = True
                except Exception as exc:  # noqa: BLE001 - captured for assertions
                    error = exc
            else:
                deadline_exceeded = True
                self.close()  # before anything else: late tool calls can't be injected or counted
                task.cancel()
                cancel_requested = True
                finished, _ = await asyncio.wait({task}, timeout=grace)
                if finished:
                    if task.cancelled():
                        cancelled = True  # confirmed
                    else:
                        # It ignored cancellation but completed within the grace period.
                        try:
                            output = task.result()
                        except Exception as exc:  # noqa: BLE001
                            error = exc
                else:
                    still_running = True  # suppressed cancellation and is still going
                    task.add_done_callback(_retrieve_quietly)
                    self._stragglers.append(task.done)
                if not is_async and not thread_done.is_set():
                    # Cancelling the task cannot stop a sync agent's thread.
                    still_running = True
                    cancelled = False
                    self._stragglers.append(thread_done.is_set)
                if not stream_done.is_set():
                    # Nor the thread reading a sync stream: the agent's code is still running.
                    still_running = True
                    cancelled = False
                    self._stragglers.append(stream_done.is_set)
            return self._result(
                input,
                output,
                error,
                start,
                timeout,
                deadline_exceeded,
                still_running,
                cancelled=cancelled,
                cancel_requested=cancel_requested,
                mark=mark,
            )
        finally:
            self._end_run()

    def _begin_run(self) -> None:
        """One run at a time per probe. Results hold the calls since the previous
        result, which can't be attributed to one of two runs that overlap in time:
        one agent's result could then pass on another agent's calls."""
        with self._lock:
            if self._running:
                raise ProbeError(
                    "another run is already in progress on this probe; overlapping "
                    "runs can't be told apart in the evidence, so one result could "
                    "pass on another agent's calls. Use a separate probe for each "
                    "concurrent run (`with probe() as p:` per agent)"
                )
            self._running = True

    def _end_run(self) -> None:
        with self._lock:
            self._running = False

    def _run_mark(self) -> tuple[int, dict[int, int]]:
        """Where the next result's evidence starts: the end of the evidence of the last
        result produced before the run began (the start of the probe for the
        first run). Calls made between runs belong to the next run; calls from
        earlier runs never do. Runs can't overlap (see _begin_run)."""
        with self._lock:
            calls, models = self._evidence_mark
            return calls, dict(models)

    def _result(
        self,
        input: Any,
        output: Any,
        error: BaseException | None,
        start: float,
        timeout: float | None,
        deadline_exceeded: bool,
        still_running: bool,
        *,
        cancelled: bool,
        cancel_requested: bool = False,
        mark: tuple[int, dict[int, int]] = (0, {}),
    ) -> ProbeResult:
        elapsed_ms = (time.perf_counter() - start) * 1000
        finished = not (still_running or cancelled)
        answer = _answer_text(output) if (finished and error is None) else None
        first_call, model_marks = mark
        with self._lock:
            models = list(self._models)
        # Before finish_run(), so none is missed. One that ends in between may be recorded.
        computing = [(m._id, *call) for m in models for call in m._unfinished_computing_calls()]
        with self._lock:
            signatures = dict(self._signatures)
            models = list(self._models)
            # The mark must match this snapshot even if another tool starts while
            # the result is assembled. Such a call belongs to the next result.
            call_end = len(self._calls)
            calls = [_snapshot(c) for c in self._calls[first_call:call_end]]
            scenarios = self.scenarios()
            tools = list(self._known_tools)
            model_ends, timeline = self._request_order.finish_run()
        recorded = {started for started, _ in timeline.values()}
        result = ProbeResult(
            # The sentinel stays internal: an omitted input is reported as None,
            # as before.
            input=None if input is _NO_INPUT else input,
            answer=answer,
            raw_output=output,
            exception=error,
            elapsed_ms=elapsed_ms,
            deadline_seconds=timeout,
            deadline_exceeded=deadline_exceeded,
            still_running=still_running,
            cancelled=cancelled,
            cancel_requested=cancel_requested,
            # The calls and model requests since the previous result (pending calls
            # included); earlier results' evidence never counts here.
            calls=calls,
            scenarios=scenarios,
            known_tools=tools,
            model_calls=[
                r
                for m in models
                for r in m._snapshot(model_marks.get(m._id, 0), model_ends.get(m._id, 0))
            ],
            model_problems=self._model_problems(),
            scripted_models=len(models),
            _model_owner=self._request_order.owner,
            _timeline=timeline,
            _computing_calls=tuple(c for c in computing if c[-1] not in recorded),
            _redactor=self._redactor,
            _signatures=signatures,
        )
        with self._lock:
            self._results.append(result)
            self._evidence_mark = (call_end, model_ends)
        return result

    # ---- gate ------------------------------------------------------------------------

    def gate(self) -> GateReport:
        """The gate over the whole probe: every required scenario exercised (from
        all calls that started while the probe was active) and every required
        assertion passed in every result."""
        with self._lock:
            assertions = [a for r in self._results for a in r.assertions]
        report = _gate(
            self.scenarios(),
            assertions,
            list(self._known_tools),
            self.calls,
            self._model_problems(),
        )

        report.failures = [self._redactor.text(f) for f in report.failures]
        return report


def _snapshot(c: CallRecord) -> CallRecord:
    """A copy whose argument snapshots are independent, so editing a result can't
    rewrite the probe's evidence. The live objects (raw_args/raw_kwargs) are the
    caller's and are deliberately not copied."""
    return dataclasses.replace(c, args=copy.deepcopy(c.args), kwargs=copy.deepcopy(c.kwargs))


async def _await(aw: Any) -> Any:
    return await aw


async def _await_and_read(aw: Any) -> Any:
    """Await *aw* (and what it returns, while that's awaitable), and read a stream it
    returns, so a coroutine's streamed answer is read like any other."""
    result = aw
    while inspect.isawaitable(result):
        result = await result
    if inspect.isasyncgen(result):
        return await aconsume(result)
    if inspect.isgenerator(result):
        return consume(result)
    return result


def _retrieve_quietly(task: asyncio.Future[Any]) -> None:
    """Consume a straggling task's outcome so asyncio doesn't log it as unhandled."""
    if not task.cancelled():
        task.exception()


def _loop_running() -> bool:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _is_async_callable(fn: Any) -> bool:
    if inspect.iscoroutinefunction(fn):
        return True
    dunder_call = getattr(fn, "__call__", None)  # noqa: B004 - objects with async __call__
    return dunder_call is not None and inspect.iscoroutinefunction(dunder_call)


def _agent_callable(agent: Any, *, prefer_async: bool) -> Callable[..., Any]:
    if prefer_async and hasattr(agent, "ainvoke"):
        return agent.ainvoke  # type: ignore[no-any-return]
    if hasattr(agent, "invoke"):
        return agent.invoke  # type: ignore[no-any-return]
    if hasattr(agent, "ainvoke"):
        return agent.ainvoke  # type: ignore[no-any-return]
    if callable(agent):
        return agent  # type: ignore[no-any-return]
    raise ProbeError(f"{type(agent).__name__} is not callable and has no invoke()")


def _answer_text(output: Any) -> str | None:
    return _answer_parts(output)[0]


def _answer_parts(output: Any) -> tuple[str | None, Any, str | None]:
    """The answer's text; the value it was made from with str() (None when it came
    from text); and the field it was read from (``"content"`` for a message), so
    ``redact_keys`` still applies to it. One function picks all three, so reports
    show what assertions check."""
    if output is None:
        return None, None, None
    if isinstance(output, str):
        return output, None, None
    if isinstance(output, StreamedOutput):
        # Strict parsing: only text from known shapes. Text read from a message's content
        # keeps that field, so redact_keys=["content"] masks it as it would unstreamed.
        return output.text, None, "content" if output._from_content else None
    if isinstance(output, dict):
        if "output" in output:
            return _answer_parts(output["output"])
        messages = output.get("messages")
        if isinstance(messages, (str, list, tuple)) and not messages:
            return "", None, None  # an explicitly empty message list: no answer text
    message = _last_message(output)
    return (str(output), output, None) if message is _NO_MESSAGE else _message_parts(message)


_NO_MESSAGE: Any = object()


def _last_message(output: Any) -> Any:
    """The message the answer is read from, or ``_NO_MESSAGE``."""
    if not isinstance(output, dict):
        return output if hasattr(output, "content") else _NO_MESSAGE
    if "output" in output:
        return _last_message(output["output"])
    messages = output.get("messages")
    if messages:
        # A list of messages (the last one is the answer), or one message on its
        # own, such as a LangGraph node update. Only that message is read, never
        # the rest of the state around it.
        return messages[-1] if isinstance(messages, (list, tuple)) else messages
    return output if "role" in output and "content" in output else _NO_MESSAGE


def _why_not_empty(output: Any) -> tuple[str, str] | None:
    """Why an answer without text still isn't an empty one: (status, message), or None. A
    stream may have items AgentProbe can't read, and the last message may hold a tool call
    or content such as an image."""
    if isinstance(output, StreamedOutput):
        if output.unparsed and (output._unread_since or not output._answered):
            # Not their names: a dict's has its keys, which redact_keys may hide.
            return (
                "unassessed",
                "the agent streamed items AgentProbe can't read (raw_output.unparsed lists "
                "their types) and no text",
            )
        other = output._other
    else:
        message = _last_message(output)
        if message is None:
            return "unassessed", "the last message is None"
        other = other_content(message)
    if other is None:
        return None
    status = "unassessed" if other == UNREAD_TEXT else "fail"
    return status, f"the last message has no text, but {other}"


def _message_parts(message: Any) -> tuple[str, Any, str | None]:
    """The text of one message: a LangChain message, an OpenAI-style ``{"role",
    "content"}`` dict, a string, or a list of content blocks. Anything else is its
    str(), with the value kept so reports can mask binary data in it."""
    key: str | None = "content"
    if isinstance(message, dict):
        content = message["content"] if "content" in message else message
        key = key if "content" in message else None
    elif hasattr(message, "content"):
        content = message.content
    else:
        content, key = message, None
    text = message_text(content)
    source = None if content is None or isinstance(content, (str, list)) else content
    return text, source, key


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


#: Plain words for what a tool call did, by the exception AgentProbe injected.
_INJECTED_WORDS = {
    "ToolCallTimeout": "timed out",
    "ToolCallRateLimited": "was rate limited",
    "ToolCallAPIError": "failed with an API error",
    "ToolCallMalformedOutput": "failed with malformed output",
}


#: Plain words for why a scripted model rejected a request.
_REJECTED_WORDS = {
    "budget_exceeded": "over its call budget",
    "exhausted": "past the end of its script",
    "overlap": "while another request was in progress",
    "unsupported": "unsupported",
    "late": "after the test ended",
    "args_failed": "tool arguments that couldn't be computed",
}


#: Plain words for what an injected fault did to a scripted-model request:
#: (one request, several requests).
_MODEL_FAULT_WORDS = {
    "rate_limit": ("was rate limited", "were rate limited"),
    "timeout": ("timed out", "timed out"),
}


#: How a required check that didn't pass ended, by its status.
_STATUS_WORDS = {
    "fail": "failed",
    "unassessed": "could not be assessed",
    "error": "could not be run",
}


def _call_outcome(call: CallRecord) -> tuple[str, str]:
    """What one tool call did, in a few words, and what about it was injected ("" when
    nothing was), for :meth:`ProbeResult.narrative`. A delayed call runs the real tool,
    so what it returned or raised is the tool's own: only the delay is injected."""
    kind = call._fault_kind if call.injected else None
    if call.status == "pending":
        return "was still running", "delay injected" if kind == "delay" else ""
    if kind == "raise":
        words = _INJECTED_WORDS.get(call.exception_type or "")
        return words or f"raised {call.exception_type}", "injected"
    if kind == "return":
        return "returned a substituted result", "injected"
    did = "returned" if call.outcome == "returned" else f"raised {call.exception_type}"
    if kind == "delay":
        return f"was slowed, then {did}", "delay injected"
    return did, "injected" if call.injected else ""


def _trace_ids(call: CallRecord) -> str:
    """`` [trace ..., span ...]`` for a call's span, so it can be found in a tracing
    backend; empty when no tracer provider recorded one (the ids are all zeros)."""
    if not call.trace_id or not call.trace_id.strip("0"):
        return ""
    return f"  [trace {call.trace_id}, span {call.span_id}]"


#: Longest narrative kept, in characters: a run with thousands of calls must not flood
#: a CI log or a JUnit file. The full call log is in the summary and to_dict().
_NARRATIVE_LIMIT = 4000


def _capped(text: str) -> str:
    """*text* (already redacted) cut at a line boundary to :data:`_NARRATIVE_LIMIT`,
    saying how much was left out."""
    if len(text) <= _NARRATIVE_LIMIT:
        return text
    kept: list[str] = []
    size = 0
    lines = text.split("\n")
    for line in lines:
        if size + len(line) + 1 > _NARRATIVE_LIMIT - 80:
            break
        kept.append(line)
        size += len(line) + 1
    if not kept:  # one enormous line: cut inside it
        kept = [lines[0][: _NARRATIVE_LIMIT - 80] + "..."]
    left = len(text) - sum(len(k) + 1 for k in kept)
    kept.append(f"(narrative shortened: {left} more characters; the call log has the rest)")
    return "\n".join(kept)


def _times(n: int) -> str:
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def _and_list(items: Sequence[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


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


__all__ = [
    "SCHEMA_VERSION",
    "Probe",
    "ProbeResult",
    "ProbeError",
    "ProbeGateError",
    "ToolScenarios",
    "CallRecord",
    "ScenarioEvidence",
    "AssertionRecord",
    "GateReport",
]
