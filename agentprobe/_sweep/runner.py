"""Runs the app once per scenario, with its model scripted and its tools stubbed."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import copy
import functools
import importlib
import inspect
import time
import types
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentprobe import _reply
from agentprobe._intercept import KEPT
from agentprobe._sweep.policy import _Policy
from agentprobe._sweep.script import STUB_RESULT
from agentprobe._threads import start_daemon
from agentprobe.errors import ProbeError

SESSION_PARAMS = ("session_id", "session", "thread_id", "conversation_id")


@dataclass
class _Run:
    policy: _Policy
    first: Any
    followup: Any
    #: The scenario's question, to tell a reply from the question echoed back.
    question: str = ""
    covered: set[str] = field(default_factory=set)  # tool names a stub covered in this run
    code: set[str] = field(default_factory=set)  # of those, the ones with code behind them
    #: Positional parameter names per stubbed plain-function tool, from its signature, so
    #: get_weather("Austin") and get_weather(city="Austin") are the same operation.
    params: dict[str, list[str]] = field(default_factory=dict)
    #: Model APIs the run called that the sweep doesn't intercept; refused, never sent.
    refused: list[str] = field(default_factory=list)
    #: LangChain tools that refused a call's arguments before any tool code ran, with why.
    rejected: dict[str, str] = field(default_factory=dict)
    #: Tools the app called past this run's stub, and how: refused.
    kept: dict[str, str] = field(default_factory=dict)
    #: The same, in the follow-up only: the first turn is judged as usual.
    followup_kept: dict[str, str] = field(default_factory=dict)
    #: The app read a finished model stream in a loop that had to be stopped.
    looped_stream: bool = False
    #: The declared error message a tool was made to return, word for word: a call's own
    #: record holds a shortened repr of it, in the shape the tool's results have.
    declared: str | None = None
    #: Where the reply is in what the agent returns, from the fault-free run; None when that
    #: run's reply didn't include the model's text.
    shape: _reply.Shape | None = None
    #: What the agent returned in that run.
    plain: Any = None


def _session_param(agent: Callable[..., Any], session: str | None) -> str | None:
    if session is not None:
        return session or None
    try:
        params = inspect.signature(agent).parameters
    except (TypeError, ValueError):
        return None
    return next((p for p in SESSION_PARAMS if p in params), None)


def _is_async(agent: Callable[..., Any]) -> bool:
    return inspect.iscoroutinefunction(agent) or inspect.iscoroutinefunction(
        getattr(agent, "__call__", None)
    )


def _runs_async(agent: Callable[..., Any]) -> bool:
    """The agent runs on an event loop: a coroutine function, or an async generator
    function (a streaming route). Both turns of a scenario then share one loop, as they
    do in a server, so state the app binds to its loop between turns keeps working."""
    call = getattr(agent, "__call__", None)
    return _is_async(agent) or inspect.isasyncgenfunction(agent) or inspect.isasyncgenfunction(call)


def _stub_one(
    p: Any,
    fn: Any,
    name: str | None,
    params: dict[str, list[str]] | None = None,
    scope: Any = None,
) -> Any:
    """A stand-in for one tool: recorded and faultable by the probe; the real code never
    runs for the sweep. Plain functions keep their signature, so bad arguments still raise
    TypeError. A call from work that outlived an intercept block (a timed-out run, a
    thread it left running) is refused, and so is one from a later block that stubs its
    tools: the app kept this stand-in. A call from code outside any block runs the real
    tool."""
    from agentprobe._intercept import _langchain

    if _langchain() is not None:  # cached: no failed import per tool
        from langchain_core.tools import BaseTool
    else:
        BaseTool = None  # type: ignore[assignment,misc]  # noqa: N806
    if BaseTool is not None and isinstance(fn, BaseTool):
        clone = fn.model_copy()
        p._register(clone.name, clone)
        p._instrument_langchain(clone, stub=lambda: STUB_RESULT)
        return clone
    if not callable(fn):
        return fn
    tool_name = name or getattr(fn, "__name__", None) or repr(fn)
    p._register(tool_name, fn)
    try:
        signature: inspect.Signature | None = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None
    if signature is not None and params is not None:
        params[tool_name] = [
            n
            for n, prm in signature.parameters.items()
            if prm.kind in (prm.POSITIONAL_ONLY, prm.POSITIONAL_OR_KEYWORD)
        ]

    def stub(*args: Any, **kwargs: Any) -> Any:
        if signature is not None:
            signature.bind(*args, **kwargs)  # the same TypeError the real function would raise
        return STUB_RESULT

    def ours() -> bool:
        """The call belongs to the sweep's block; raises if it's from a closed one, or from
        another one in which no real tool may run."""
        from agentprobe._intercept import KeptStandInError, _closed, current_scope

        current = current_scope()
        if current is not None and not current.active:  # any block's leftover work
            raise _closed(f"a call to tool {tool_name!r}")
        if scope is None or current is scope:
            return True
        if current is not None and current.tools == "stub":
            current.kept[tool_name] = KEPT
            raise KeptStandInError(
                f"refused a call to tool {tool_name!r}: the app kept the sweep's stand-in from "
                "an earlier run and called that. The real tool didn't run."
            )
        return False

    kept = _plain_attributes(fn)
    if _is_async(fn):

        async def astub(*args: Any, **kwargs: Any) -> Any:
            return stub(*args, **kwargs)

        @functools.wraps(fn, updated=())
        async def awrapper(*args: Any, **kwargs: Any) -> Any:
            if not ours():
                return await fn(*args, **kwargs)
            return await p._acall(tool_name, astub, args, kwargs, key=None)

        vars(awrapper).update(kept)
        return awrapper

    @functools.wraps(fn, updated=())
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if not ours():
            return fn(*args, **kwargs)
        return p._call(tool_name, stub, args, kwargs, key=None)

    vars(wrapper).update(kept)
    return wrapper


def _plain_attributes(fn: Any) -> dict[str, Any]:
    """The data an app attached to a tool (``get_weather.tool_info = {...}``, a decorator's
    ``name`` or ``schema``): some frameworks register a function only if it has it, so its
    stand-in carries it. Plain data and classes only: anything else could hold the real
    function, and a stand-in must never lead to it."""
    if isinstance(fn, type):
        return {}
    found = getattr(fn, "__dict__", None)
    if not isinstance(found, Mapping):
        return {}
    # Copy the metadata together to preserve aliases within the stand-in.
    return copy.deepcopy(
        {k: v for k, v in found.items() if not k.startswith("__") and _is_plain(v, fn, set())}
    )


def _is_plain(value: Any, fn: Any, seen: set[tuple[int, int]], depth: int = 0) -> bool:
    """*seen* holds the containers already accepted, with their depth: one that many others
    share is read once at each depth."""
    if isinstance(value, type):
        return not _class_holds(value, fn)
    if value is None or type(value) in (str, bytes, int, float, bool):
        return True
    if (id(value), depth) in seen:
        return True
    if depth > 20:  # nested past any schema, or a container that holds itself
        return False
    if type(value) is dict:
        held = [*value, *value.values()]
    elif type(value) in (list, tuple, set, frozenset):
        held = list(value)
    else:
        return False
    if not all(_is_plain(v, fn, seen, depth + 1) for v in held):
        return False
    seen.add((id(value), depth))
    return True


def _class_holds(cls: type, fn: Any) -> bool:
    """*cls* has the tool's own function as an attribute (``handler = staticmethod(tool)``)."""
    real = getattr(fn, "__func__", fn)

    def leads(value: Any) -> bool:
        for _ in range(20):
            if value is real:
                return True
            if isinstance(value, (staticmethod, classmethod, types.MethodType)):
                value = value.__func__
            elif isinstance(value, functools.partial):
                value = value.func
            elif isinstance(value, types.FunctionType) and "__wrapped__" in vars(value):
                value = vars(value)["__wrapped__"]
            else:
                return False
        return True

    return any(leads(v) for c in cls.__mro__[:-1] for v in vars(c).values())


def _stub_registry(p: Any, obj: Any, params: dict[str, list[str]], scope: Any = None) -> Any:
    """Stub every tool in a dict ``{name: tool}``, a list, or a single tool."""
    if isinstance(obj, dict):
        return type(obj)((k, _stub_one(p, v, str(k), params, scope)) for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        stubbed = [_stub_one(p, v, None, params, scope) for v in obj]
        return tuple(stubbed) if isinstance(obj, tuple) else stubbed
    return _stub_one(p, obj, None, params, scope)


#: Per registry, (module id, attribute) -> (the real registry, every stubbed copy the
#: sweep installed there since). Kept until work from every sweep block has ended. A
#: function beside its schema has its dict's id and its key there.
_STUBBED: dict[tuple[int, Any], tuple[Any, list[Any]]] = {}


def _held(owner: Any, key: Any) -> Any:
    """An attribute of a module, or a value of a dict that keeps a tool beside its schema."""
    return owner.get(key) if type(owner) is dict else getattr(owner, key)


def _put(owner: Any, key: Any, value: Any) -> None:
    if type(owner) is dict:
        owner[key] = value
    else:
        setattr(owner, key, value)


def _original(module: Any, attr: Any) -> Any:
    """The registry to stub: the real one, even if an earlier sweep's stubbed copy is
    still installed for work that outlived it."""
    current = _held(module, attr)
    held = _STUBBED.get((id(module), attr))
    if held is not None and any(stub is current for stub in held[1]):
        return held[0]
    return current


def _install(module: Any, attr: Any, original: Any, stubbed: Any) -> None:
    """Install *stubbed*, remembering *original* as the registry to put back. If the app
    replaced its registry while an earlier sweep's copy was installed, *original* is the
    replacement: that's the one to restore, not the registry the earlier sweep saw."""
    key = (id(module), attr)
    held = _STUBBED.get(key)
    stubs = held[1] if held is not None else []
    _STUBBED[key] = (original, [*stubs, stubbed])
    _put(module, attr, stubbed)


def _restore_when_work_ends(module: Any, attr: Any) -> None:
    """Put the real registry back once no sweep block is active and all work started
    from one has finished: the scenario's turns (a timed-out first turn or follow-up
    included) and any thread, pool job or task they left running. Until then that work
    keeps the stubs, which refuse its calls. A registry someone else installed in the
    meantime is left alone."""
    from agentprobe._intercept import after_work_ends

    key = (id(module), attr)

    def restore() -> None:
        held = _STUBBED.pop(key, None)
        if held is None:
            return  # restored already, by another sweep's cleanup for this registry
        original, stubs = held
        if any(stub is _held(module, attr) for stub in stubs):
            _put(module, attr, original)

    after_work_ends(restore)


def _resolve(spec: str) -> tuple[Any, str]:
    module_name, sep, attr = spec.partition(":")
    if not sep or not attr:
        raise ProbeError(f"tools_from entries look like 'my_app.tools:TOOLS', got {spec!r}")
    return importlib.import_module(module_name), attr


def _registry_items(obj: Any) -> list[tuple[str, Any]]:
    """(name, function) for each entry of a tools_from registry."""
    if isinstance(obj, dict):
        return [(str(k), v) for k, v in obj.items()]
    items = obj if isinstance(obj, (list, tuple)) else [obj]
    return [
        (str(getattr(t, "name", None) or getattr(t, "__name__", "")), t)
        for t in items
        if getattr(t, "name", None) or getattr(t, "__name__", "")
    ]


def _registry_names(obj: Any) -> set[str]:
    if isinstance(obj, dict):
        return {str(k) for k in obj}
    items = obj if isinstance(obj, (list, tuple)) else [obj]
    return {str(getattr(t, "name", None) or getattr(t, "__name__", "")) for t in items} - {""}


class _LoopTimeout(Exception):
    """The agent blocked its event loop or its shutdown past the turn deadline."""

    def __init__(self, followup: bool, kept: dict[str, str]) -> None:
        super().__init__()
        self.followup = followup
        self.kept = kept  # as in _Run, from both turns


class _Runner:
    def __init__(
        self,
        agent: Callable[..., Any],
        question: str,
        session: str | None,
        followup: bool,
        timeout: float,
        tools_from: Sequence[str] = (),
    ) -> None:
        self.agent = agent
        self.question = question
        self.session = session
        self.followup = followup and session is not None
        self.timeout = timeout
        self.tools_from = [_resolve(spec) for spec in tools_from]
        self.registry = set().union(
            *(_registry_names(getattr(module, attr)) for module, attr in self.tools_from)
        )
        #: ``tools_from`` name -> where else the app holds its real function.
        self.elsewhere: dict[str, str] = {}
        #: The dicts that keep a ``tools_from`` function beside its schema: stubbed there too.
        self.records: list[tuple[dict[Any, Any], Any, str]] = []
        #: The last run's (name, stub) pairs: what an app that copied its registry then holds.
        self.stand_ins: list[tuple[str, Any]] = []

    def check_registry_bindings(self) -> None:
        """Refuse ambiguous dispatch before relaxing a schema match for extra fields.

        A module can keep a second tool map under another name. Stubbing just one map
        leaves the other live, even if both expose the very same function.
        """
        registered = {(id(module), attr) for module, attr in self.tools_from}
        for module, attr in self.tools_from:
            original = _original(module, attr)
            for name, _ in _registry_items(original):
                for other, value in vars(module).items():
                    if (id(module), other) in registered or type(value) is not dict:
                        continue
                    if callable(value.get(name)):
                        raise ProbeError(
                            f"extra_tool_args cannot verify dispatch for {name!r}: "
                            f"{module.__name__}:{attr} and {module.__name__}:{other} "
                            "both contain a callable under that name. Register every "
                            "dispatch map with tools_from or remove the ambiguity."
                        )

    def registry_functions(self) -> dict[str, Any]:
        """Each ``tools_from`` name and the app's own function behind it (what a run's
        policy gets as ``registry``)."""
        return {
            name: fn
            for module, attr in self.tools_from
            for name, fn in _registry_items(_original(module, attr))
        }

    def find_other_references(self) -> None:
        """Look for the tools whose real code a call could reach past the stub. They get no
        scripted call."""
        from agentprobe._references import other_references

        entries = [(module, attr, _original(module, attr)) for module, attr in self.tools_from]
        functions = [item for _, _, obj in entries for item in _registry_items(obj)]
        places, records = other_references(entries, functions, self.stand_ins)
        self.elsewhere.update(places)
        known = {(id(record), key) for record, key, _ in self.records}
        self.records += [r for r in records if (id(r[0]), r[1]) not in known]

    def run(self, policy: _Policy, rules: Callable[[Any], None] | None = None) -> _Run:
        from agentprobe._intercept import (
            code_tool_names,
            covered_tool_names,
            current_scope,
        )
        from agentprobe._own_name import refuse_real_calls
        from agentprobe.probe import Probe

        sid = f"agentprobe-sweep-{uuid.uuid4().hex[:8]}"
        extra = {self.session: sid} if self.session else {}
        with Probe(enforce=False) as p:
            with p.intercept(policy, tools="stub", stub_result=STUB_RESULT):
                scope = current_scope()
                params: dict[str, list[str]] = {}
                installed: list[tuple[Any, Any]] = []
                stubs: dict[str, Any] = {}
                try:
                    for module, attr in self.tools_from:
                        original = _original(module, attr)
                        stubbed = _stub_registry(p, original, params, scope)
                        _install(module, attr, original, stubbed)
                        installed.append((module, attr))
                        stubs.update(_registry_items(stubbed))
                    for record, key, name in self.records:
                        # Unless the app has emptied it, or taken the tool out of its registry.
                        if name in stubs and callable(_held(record, key)):
                            own = _original(record, key)
                            if any(own is stub for _, stub in self.stand_ins):
                                own = self.registry_functions()[name]
                            _install(record, key, own, stubs[name])
                            installed.append((record, key))
                    self.stand_ins = list(stubs.items())
                    functions = [
                        item
                        for module, attr in self.tools_from
                        for item in _registry_items(_original(module, attr))
                    ]
                    policy.registry = dict(functions)
                    refuse_real_calls(functions)  # two registries can share a name
                    run = self._turns(p, policy, extra, rules, scope)
                    run.covered = (covered_tool_names() | self.registry) - set(self.elsewhere)
                    run.code = code_tool_names() | set(self.registry)
                    run.params = params
                    run.refused = list(scope.refused) if scope is not None else []
                    run.rejected = dict(scope.rejected) if scope is not None else {}
                    if scope is not None:
                        run.followup_kept = {
                            tool: how for tool, how in scope.kept.items() if tool not in run.kept
                        }
                    run.looped_stream = scope is not None and scope.looped_stream
                    return run
                finally:
                    # Only what was installed, restored when the block's work has ended:
                    # at the block's end, or later if a turn or its threads outlive it.
                    for module, attr in reversed(installed):
                        _restore_when_work_ends(module, attr)

    def _turns(
        self,
        p: Any,
        policy: _Policy,
        extra: dict[str, Any],
        rules: Callable[[Any], None] | None,
        scope: Any,
    ) -> _Run:
        """The question, then (with a session) the follow-up, in one probe. No follow-up
        after a run that didn't finish: the probe is closed and the run is still going."""
        if rules is not None:
            rules(p)
        kept: dict[str, str] = {}
        if _runs_async(self.agent):
            from agentprobe._probe.checks import _finite_number

            budget = _finite_number("timeout", self.timeout, low=0.0)
            grace = 1.0
            followup_start: float | None = None

            async def call(question: str) -> Any:
                result = self.agent(question, **extra)
                # An async generator is returned as it is: p.arun reads it on this loop.
                return await result if inspect.isawaitable(result) else result

            async def stopped(question: str) -> Any:
                from agentprobe._sweep.stopped import run_and_stop

                return await run_and_stop(p, policy, lambda: self.agent(question, **extra))

            async def turns() -> tuple[Any, Any]:
                nonlocal followup_start
                first = await p.arun(
                    stopped if policy.kind == "stopped" else call,
                    self.question,
                    timeout=budget,
                    cancel_grace=grace,
                )
                kept.update(scope.kept if scope is not None else {})
                _reply.keep(first)
                policy.new_turn()
                second = None
                # A timed-out turn closes the probe even if it ignores cancellation.
                if self.followup and not first.still_running and not first.deadline_exceeded:
                    followup_start = time.monotonic()
                    second = await p.arun(
                        call, policy.followup_question, timeout=budget, cancel_grace=grace
                    )
                return first, second

            # asyncio.run waits for cancelled tasks again during shutdown. Bound that
            # wait outside the loop. The intercept tracks its daemon thread, keeping
            # late calls refused and registry stubs installed until the thread exits.
            ctx = contextvars.copy_context()
            worker = start_daemon(lambda: ctx.run(asyncio.run, turns()))
            limit = budget + grace
            concurrent.futures.wait([worker], timeout=limit)
            if not worker.done() and followup_start is not None:
                remaining = followup_start + limit - time.monotonic()
                concurrent.futures.wait([worker], timeout=max(0.0, remaining))
            if not worker.done():
                raise _LoopTimeout(
                    followup_start is not None, dict(scope.kept) if scope is not None else {}
                )
            first, second = worker.result()
            return _Run(policy, first, second, question=self.question, kept=kept)

        def call_sync(question: str) -> Any:
            return self.agent(question, **extra)

        first = p.run(call_sync, self.question, timeout=self.timeout)
        kept.update(scope.kept if scope is not None else {})
        _reply.keep(first)
        policy.new_turn()
        second = None
        if self.followup and not first.still_running and not first.deadline_exceeded:
            second = p.run(call_sync, policy.followup_question, timeout=self.timeout)
        return _Run(policy, first, second, question=self.question, kept=kept)
