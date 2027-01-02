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
import functools
import inspect
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from typing import Any

from agentprobe._otel import get_tracer, record_error
from agentprobe._probe.agent import (
    _NO_INPUT,
    _agent_call_args,
    _agent_callable,
    _await_and_read,
    _is_async_callable,
    _loop_running,
    _retrieve_quietly,
)
from agentprobe._probe.answer import _answer_text
from agentprobe._probe.changes import (
    _changer,
    _drop,
    _Edit,
    _null,
    _path_parts,
    _rename,
    _retype,
    _truncate,
    _Unchanged,
)
from agentprobe._probe.checks import _count, _finite_number, _signature_of
from agentprobe._probe.gate import _gate
from agentprobe._probe.narrative import _NARRATIVE_LIMIT as _NARRATIVE_LIMIT
from agentprobe._probe.raised import _fault_factory, _fault_label
from agentprobe._probe.records import (
    AssertionRecord,
    CallRecord,
    GateReport,
    ScenarioEvidence,
    _snapshot,
)
from agentprobe._probe.result import SCHEMA_VERSION, ProbeResult
from agentprobe._probe.rules import _Action, _evidence, _first_calls, _Rule
from agentprobe._probe.tools import (
    _WRAPPED_MARK,
    _artifact_adapter,
    _identity,
    _is_langchain_tool,
    _label,
    _public_kwargs,
    _same_identity,
    _tool_name,
)
from agentprobe._probe.values import _EXCEPTION_PREVIEW, _exact_or_opaque, _jsonable, _short
from agentprobe._redaction import RedactionPattern, Redactor
from agentprobe._stream import aconsume, consume
from agentprobe._text import exc_text as _exc_text
from agentprobe._threads import start_daemon
from agentprobe.errors import AgentProbeError, ProbeError
from agentprobe.script import Step
from agentprobe.scripted_model import (
    ModelCallRecord as ModelCallRecord,
    ScriptedModel,
    _RequestOrder,
)

_tracer = get_tracer(__name__)


#: ``agentprobe.fault.kind`` for each scenario action.
_FAULT_KINDS = {"raise": "error", "return": "return", "delay": "delay", "change": "change"}


def _fault_attributes(action: _Action) -> dict[str, Any]:
    attributes: dict[str, Any] = {
        "failure.injected": True,
        "agentprobe.fault.injected": True,
        "agentprobe.fault.kind": _FAULT_KINDS.get(action.kind, action.kind),
    }
    if action.rule_id is not None:
        attributes["agentprobe.scenario.id"] = action.rule_id
        attributes["agentprobe.fault.injection"] = action.injection
    return attributes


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
        "failure.injected": False,
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": name,
        "gen_ai.tool.type": "function",
        "agentprobe.fault.injected": False,
    }
    # Whether a data fault changes anything is known once the tool has returned: the
    # probe sets its attributes then.
    if action is not None and action.kind != "change":
        attributes.update(_fault_attributes(action))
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
_ACTIVE_WRAPPERS: contextvars.ContextVar[frozenset[int]] = contextvars.ContextVar(
    "agentprobe_active_wrappers", default=frozenset()
)


class ProbeGateError(AgentProbeError, AssertionError):
    """A required scenario was not exercised or a required assertion did not pass.

    An ``AssertionError``, so test runners report it as a test failure."""


class ToolScenarios:
    """Builder returned by :meth:`Probe.on`. Each method adds one scenario rule.

    All rules are deterministic except :meth:`with_probability`. Rules for the
    same tool form a sequence: each call is offered to the rules in declaration
    order, and each rule counts only the calls that reach it. So
    ``fail_first(1).returns("stale", times=2)`` fails call 1, returns stale data
    for calls 2 and 3, and lets call 4 through. A rule that applies to every call
    (``always_fail()``, or ``times=None``) must be the last rule for its tool;
    adding one after it raises :class:`ProbeError`.

    :meth:`drops`, :meth:`renames`, :meth:`retypes`, :meth:`nulls` and
    :meth:`truncates` run the real tool and change one thing in a copy of what it
    returned: a dict, a list, or a string that holds JSON. *path* names a field, or a
    nested one with dots (``"user.name"``). A call counts as injected only if its
    output changed. One that could not be changed (the field is missing, say) still
    uses up its turn, and the report says why. They are experimental: they may change
    in any release.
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

    def _changes(
        self, what: str, parts: list[str], edit: _Edit, times: int | None, required: bool
    ) -> ToolScenarios:
        count = _count("times", times, allow_none=True)
        label = "every call" if count is None else _first_calls(count)
        change = _changer(parts, edit)
        self._probe._add_rule(
            self._tool,
            f"{self._tool}: {what} for {label}",
            required,
            count,
            lambda i: _Action("change", change=change) if count is None or i <= count else None,
            consumes_every_call=count is None,
        )
        return self

    def drops(self, path: str, *, times: int | None = 1, required: bool = True) -> ToolScenarios:
        """Experimental: remove the field at *path* from what the tool returned."""
        return self._changes(f"drop {path!r}", _path_parts("drops", path), _drop(), times, required)

    def renames(
        self,
        path: str,
        *,
        to: str,
        overwrite: bool = False,
        times: int | None = 1,
        required: bool = True,
    ) -> ToolScenarios:
        """Experimental: rename the field at *path* to *to*, a plain name in the same
        dict. If that dict has a field *to* already, nothing is injected, unless
        ``overwrite=True``."""
        parts = _path_parts("renames", path)
        if _path_parts("renames", to) != [to] or to == parts[-1]:
            raise ProbeError(
                f"renames(to) must be another name for the field, without a dot, got {to!r}"
            )
        edit = _rename(path, to, overwrite)
        self._changes(f"rename {path!r} to {to!r}", parts, edit, times, required)
        self._probe._redactor.renamed(parts[-1], to)
        return self

    def retypes(
        self, path: str, *, to: type, times: int | None = 1, required: bool = True
    ) -> ToolScenarios:
        """Experimental: turn the field at *path* into the type *to*, as ``to(value)``
        does: ``retypes("total", to=str)`` makes ``12.5`` the text ``"12.5"``."""
        parts = _path_parts("retypes", path)
        if not isinstance(to, type):
            raise ProbeError(f"retypes(to) must be a type such as str or int, got {to!r}")
        what = f"turn {path!r} into {to.__name__}"
        return self._changes(what, parts, _retype(path, to), times, required)

    def nulls(self, path: str, *, times: int | None = 1, required: bool = True) -> ToolScenarios:
        """Experimental: set the field at *path* to ``None`` (``null`` in JSON)."""
        parts = _path_parts("nulls", path)
        return self._changes(f"set {path!r} to None", parts, _null(path), times, required)

    def truncates(
        self, path: str | None = None, *, to: int, times: int | None = 1, required: bool = True
    ) -> ToolScenarios:
        """Experimental: keep only the first *to* items of the list at *path*, or of the
        output itself when the tool returns a list and no *path* is given."""
        parts = [] if path is None else _path_parts("truncates", path)
        if isinstance(to, bool) or not isinstance(to, int) or to < 0:
            raise ProbeError(f"truncates(to) must be a whole number of items, got {to!r}")
        what = f"cut {'the output' if path is None else repr(path)} to {to} item{'s' * (to != 1)}"
        return self._changes(what, parts, _truncate(path, to), times, required)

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


_ITERATOR_UNSUPPORTED = (
    "returned a lazy iterator (a generator, map(), a file, ...), which AgentProbe does "
    "not support yet: errors raised while it is consumed are not observed. Wrap a "
    "function that consumes it and returns a list or the result instead"
)


#: The tool-call ID of the LangChain tool run in progress in this context, set by the
#: intercept's ``BaseTool.run``/``arun`` hooks and stored on the call record.
_TOOL_CALL_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agentprobe_tool_call_id", default=None
)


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
                    action = a
                    a.rule_id = rule.rule_id
                    if a.kind != "change":  # counted once the tool has returned (_changed)
                        rule_hit = rule
                        rule.injected += 1
                        a.injection = rule.injected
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
                injected=rule_hit is not None,
                fault=self._redactor.text(rule_hit.description) if rule_hit else None,
                rule_id=rule_hit.rule_id if rule_hit else None,
                started_seq=self._seq,
                _tool_call_id=_TOOL_CALL_ID.get(),
                _fault_kind=action.kind if action is not None and rule_hit else None,
            )
            self._calls.append(rec)
            return rec, action

    def _changed(
        self,
        rec: CallRecord,
        action: _Action,
        result: Any,
        adapt: Callable[[Any], Any] | None,
        span: Any,
    ) -> Any:
        """What the agent gets when a data fault is due for this call: the tool's output
        with the change. It counts as injected only here, and only if the output changed."""
        assert action.change is not None and action.rule_id is not None
        # ``(content, artifact)``: the model sees the content only.
        paired = adapt is not None and isinstance(result, tuple) and len(result) == 2
        changed, reason = result, None
        try:
            changed = action.change(result[0] if paired else result)
        except _Unchanged as exc:
            reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - an odd container: the agent gets it as it is
            reason = f"the output can't be changed ({type(exc).__name__})"
        with self._lock:
            if not self._active:
                return result  # the probe closed meanwhile: nothing is injected after that
            rule = self._rules[action.rule_id - 1]
            if reason is not None:
                rule.unchanged[reason] = None
                return result
            rule.injected += 1
            action.injection = rule.injected
            rec.injected, rec.rule_id, rec._fault_kind = True, rule.rule_id, action.kind
            rec.fault = self._redactor.text(rule.description)
            rec.original_value = _short(result, redactor=self._redactor)
        try:
            for name, value in _fault_attributes(action).items():
                span.set_attribute(name, value)
        except Exception:  # noqa: BLE001 - telemetry must not change what the agent sees
            pass
        return (changed, result[1]) if paired else changed

    def _complete(
        self,
        rec: CallRecord,
        *,
        value: Any = None,
        exc: BaseException | None = None,
        started: float,
        action: _Action | None = None,
    ) -> None:
        with self._lock:
            if exc is not None and action is not None and action.kind == "change":
                assert action.rule_id is not None
                reason = f"the tool itself raised {type(exc).__name__}"
                self._rules[action.rule_id - 1].unchanged[reason] = None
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
                    if action is not None and action.kind == "change":
                        result = self._changed(rec, action, result, adapt, span)
        except BaseException as exc:
            self._complete(rec, exc=exc, started=started, action=action)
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
                    if action is not None and action.kind == "change":
                        result = self._changed(rec, action, result, adapt, span)
        except BaseException as exc:
            self._complete(rec, exc=exc, started=started, action=action)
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


# They're defined in agentprobe._probe; this is where they're imported from, and what a
# traceback or a pickle should name.
for _public in (
    AssertionRecord,
    CallRecord,
    GateReport,
    ProbeResult,
    ScenarioEvidence,
):
    _public.__module__ = "agentprobe.probe"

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
