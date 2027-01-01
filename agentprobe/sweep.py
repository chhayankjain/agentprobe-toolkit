"""Failure sweep: run an agent through a standard set of failures with
no hand-written scenarios and no wiring.

    from agentprobe.sweep import sweep

    def test_agent_survives_failures():
        report = sweep(my_app.answer, "Did order 42 ship?")
        report.assert_ok()

``sweep`` uses :meth:`Probe.intercept` (LangChain apps): every chat model is served
by a policy, and every tool is stubbed (the real tool never runs). It finds the tools
from the model's bound tool schemas, makes valid arguments from those schemas, and
runs each scenario in a fresh probe:

- each tool: a normal call (baseline), raises an error, times out, is rate limited,
  returns nothing; an MCP tool also loses its server connection;
- the model: calls a tool that doesn't exist, sends invalid arguments, keeps calling
  tools, returns an empty reply, asks for two calls at once while one of them fails;
- opt-in (``slow_tool=``): a tool takes a set time before it returns;
- opt-in (``side_effects=``): a tool that acts (a charge, a refund, an email) takes effect,
  but the app sees a timeout.

Built-in checks: the request doesn't end with an exception; a stuck model is stopped
by the app; a call that already succeeded isn't run again; and, when the agent takes a
session argument, the next question in the same session reaches the model and gets
its own answer.

What it can't know: whether a reply is *good*. The scripted replies are fixed text,
so a pass means the agent handled the failure without crashing, looping or losing the
conversation, not that a real model would answer well.
"""

from __future__ import annotations

import functools
import inspect
import json
import keyword
import os
import pathlib
import re
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from typing import Any, NoReturn, ParamSpec

from agentprobe import _reply
from agentprobe._sweep.causes import CAUSES, cause_text as cause_text
from agentprobe._sweep.faults import (
    _DECLARABLE,
    Declared as Declared,
    McpTools as McpTools,
    _beyond_hint,
    _declared_errors,
    _elsewhere_detail,
    _faults_of,
    _mcp_faults,
    _require_requested,
)
from agentprobe._sweep.judge import (
    _KEPT_NOTES,
    _custom_tools_sentence,
    _empty_answer,
    _exc,
    _forced_hint,
    _kept_detail,
    _no_tools_note,
    _result,
    _says,
    _scenario_label,
    _Stop,
    _unread_object,
    _unread_stream,
)
from agentprobe._sweep.kinds import (
    _CAUSE_ADDED_IN as _CAUSE_ADDED_IN,
    _FAULT_WORDS,
    _KIND_ADDED_IN as _KIND_ADDED_IN,
    _PER_TOOL_KINDS,
    _RAISING_KINDS,
    SCENARIO_KINDS,
)
from agentprobe._sweep.model_scenarios import _model_scenarios, _ran_cut_off as _ran_cut_off
from agentprobe._sweep.policy import (
    SweepCapReached,
    _cut_off as _cut_off,
    _cut_value as _cut_value,
    _Policy,
    _unpaired_call as _unpaired_call,
)
from agentprobe._sweep.report import (
    _REDACTOR,
    SWEEP_SCHEMA_VERSION,
    ScenarioResult,
    SweepCall,
    SweepReport,
    _descriptor as _descriptor,
)
from agentprobe._sweep.runner import (
    SESSION_PARAMS as SESSION_PARAMS,
    _LoopTimeout,
    _plain_attributes as _plain_attributes,
    _Run,
    _Runner,
    _session_param,
    _stub_one as _stub_one,
)
from agentprobe._sweep.schemas import (
    _example as _example,
    _variant as _variant,
    _with_extras,
    example_args,
)
from agentprobe._sweep.script import (
    FIRST_REPLY as FIRST_REPLY,
    FOLLOWUP_QUESTION as FOLLOWUP_QUESTION,
    FOLLOWUP_REPLY as FOLLOWUP_REPLY,
    MISSING_TOOL as MISSING_TOOL,
    NARRATION as NARRATION,
    REPLY,
    SIMULATED,
    STUB_RESULT as STUB_RESULT,
)
from agentprobe._sweep.stopped import _stopped_scenario
from agentprobe._sweep.tool_scenarios import _tool_scenarios
from agentprobe._sweep.words import _UNVERIFIED as _UNVERIFIED, _and, _some
from agentprobe._text import exc_text
from agentprobe.errors import ProbeError


def _needs_main_thread(exc: BaseException | None) -> bool:
    return isinstance(exc, (ValueError, RuntimeError)) and "only works in main thread" in exc_text(
        exc
    )


#: Model clients an app calls directly, so its tools are plain functions: the OpenAI SDK's
#: chat completions, its Responses API and the Anthropic SDK (agentprobe._sdk_http).
_SDK_MODELS = {"Completions", "AsyncCompletions", "OpenAIResponses", "AnthropicMessages"}


def _slow_targets(
    value: float | Mapping[str, float] | None,
    wanted: frozenset[str],
    timeout: float,
    targeted: bool,
) -> float | dict[str, float] | None:
    """Validate slow_tool: seconds for the first tool whose normal call works, or
    ``{tool: seconds}``. It runs only when asked for: it takes real time."""
    example = "e.g. slow_tool=35 (seconds), or {'search': 35}"
    if value is None:
        if targeted and "tool_slow" in wanted:
            raise ProbeError(
                f"the tool_slow scenario needs a delay: pass slow_tool=<seconds>, {example}"
            )
        return None
    if "tool_slow" not in wanted:
        raise ProbeError('slow_tool is set, but include= leaves out "tool_slow"; add it')

    def seconds(given: Any, where: str) -> float:
        if isinstance(given, bool) or not isinstance(given, (int, float)):
            raise ProbeError(f"slow_tool{where} takes seconds as a number, {example}")
        s = float(given)
        if not s > 0 or s == float("inf"):
            raise ProbeError(
                f"slow_tool{where} must be a positive number of seconds, got {given!r}"
            )
        if s >= timeout:
            raise ProbeError(
                f"slow_tool{where} ({s:g} s) must be below the sweep's timeout ({timeout:g} s); "
                "raise timeout="
            )
        return s

    if isinstance(value, Mapping):
        if not value:
            raise ProbeError(f"slow_tool={{}} names no tool, {example}")
        out = {}
        for name, given in value.items():
            if not isinstance(name, str):
                raise ProbeError(f"slow_tool keys are tool names, {example}")
            out[name] = seconds(given, f"[{name!r}]")
        return out
    return seconds(value, "")


def _side_effects(value: Any, wanted: frozenset[str]) -> dict[str, str | None]:
    """Validate side_effects: tool names, each with the argument that carries its
    idempotency key (or None)."""
    example = "e.g. side_effects=['refund'], or {'refund': 'idempotency_key'}"
    if isinstance(value, str) or not isinstance(value, (Mapping, list, tuple, set, frozenset)):
        raise ProbeError(f"side_effects takes a list of tool names, {example}")
    acting = dict(value) if isinstance(value, Mapping) else dict.fromkeys(value)
    for name, key in acting.items():
        if not isinstance(name, str) or not name:
            raise ProbeError(f"side_effects names tools, {example}")
        if key is not None and (not isinstance(key, str) or not key):
            raise ProbeError(
                f"side_effects[{name!r}] is the name of the argument that carries the "
                f"idempotency key, or None, {example}"
            )
    if acting and "side_effect_timeout" not in wanted:
        raise ProbeError(
            'side_effects is set, but include= leaves out "side_effect_timeout"; add it'
        )
    return acting


def _wanted_kinds(include: Sequence[str] | None) -> frozenset[str]:
    if include is None:
        return frozenset(SCENARIO_KINDS)
    if isinstance(include, str):
        raise ProbeError(f"include takes a list of scenario kinds, e.g. include=[{include!r}]")
    kinds = list(include)
    if not kinds:
        raise ProbeError(
            "include=[] selects no scenarios; omit include to run them all, or name some of: "
            + _and(list(SCENARIO_KINDS))
        )
    unknown = [k for k in kinds if k not in SCENARIO_KINDS]
    if unknown:
        raise ProbeError(
            f"unknown scenario kind(s) in include: {_and([repr(k) for k in unknown])}; "
            f"choose from {_and(list(SCENARIO_KINDS))}"
        )
    return frozenset(kinds)


_P = ParamSpec("_P")


def _autosave(fn: Callable[_P, SweepReport]) -> Callable[_P, SweepReport]:
    """Save each report to the directory in ``AGENTPROBE_REPORT_DIR``, when it's set (the
    GitHub Action sets it), named after the pytest test that ran the sweep."""

    @functools.wraps(fn)
    def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> SweepReport:
        from agentprobe import _netguard

        report = fn(*args, **kwargs)
        # Include the gap before either automatic or explicit serialization. An app
        # can catch the refusal and return a plausible answer from a fallback.
        if refused := _netguard.spawns():
            report.results.append(
                ScenarioResult(
                    "subprocess coverage",
                    "untested",
                    f"Not passed: the app tried to start {sum(refused.values())} other "
                    f"program(s). The offline guard refused {_netguard.program_names(refused)}. "
                    "Behavior with the blocked programs wasn't tested. "
                    "Use --allow-subprocesses only if safe offline.",
                    kind="subprocess",
                )
            )
        folder = os.environ.get("AGENTPROBE_REPORT_DIR")
        if folder:
            question = args[1] if len(args) > 1 else kwargs.get("question", "")
            _save_in(report, folder, _sweep_signature(str(question), kwargs))
        return report

    return wrapper


#: ``AGENTPROBE_REPORT_KEY`` when this module was imported, usually before the app's code
#: ran, in case the app scrubs ``*_KEY`` variables (see :func:`_report_key`).
_KEY_AT_IMPORT = os.environ.get("AGENTPROBE_REPORT_KEY", "")


def _report_key() -> str:
    """The report key: from the environment, else as the pytest plugin saw it when pytest
    started, else as it was when this module was imported."""
    plugin = sys.modules.get("agentprobe.pytest_plugin")
    return (
        os.environ.get("AGENTPROBE_REPORT_KEY")
        or getattr(plugin, "report_key", lambda: "")()
        or _KEY_AT_IMPORT
    )


def _current_test() -> tuple[str, str | None]:
    """What ran the sweep: (an identity safe to show; the full ID or None). A pytest test,
    from the pytest plugin when it's loaded, otherwise from ``PYTEST_CURRENT_TEST`` (whose
    display drops the parameters); outside pytest, the script (see :func:`_script_name`)."""
    plugin = sys.modules.get("agentprobe.pytest_plugin")
    shown = getattr(plugin, "current_test", lambda: None)()
    if isinstance(shown, str):
        return shown, getattr(plugin, "current_test_nodeid", lambda: None)()
    # Only when this process is pytest: a script started from a test inherits the
    # variable, and must be named as itself, not as that test.
    test = os.environ.get("PYTEST_CURRENT_TEST", "").rsplit(" (", 1)[0] if _is_pytest() else ""
    if test:
        return _without_params(test), test
    script = _script_name()
    return script, script or None


def _is_pytest() -> bool:
    """This process was started as pytest (``pytest`` or ``python -m pytest``)."""
    path = pathlib.Path(sys.argv[0] if sys.argv else "")
    return path.name in ("pytest", "py.test") or (
        path.name == "__main__.py" and path.parent.name == "pytest"
    )


def _sweep_call(
    agent: Any, tools_from: Sequence[str], include: Sequence[str] | None, options: dict[str, bool]
) -> SweepCall | None:
    """How a test would call this sweep, or None when it couldn't import *agent* by name."""
    name = getattr(agent, "__name__", None)
    module = getattr(agent, "__module__", None)
    if not isinstance(name, str) or not name.isidentifier() or not isinstance(module, str):
        return None
    if getattr(sys.modules.get(module), name, None) is not agent:
        return None  # a closure, a lambda, a method or a decorated stand-in
    if module == "__main__":
        main = sys.modules[module]
        # ``python -m package.agent`` knows the module's full name, a script only its file's.
        module = getattr(getattr(main, "__spec__", None), "name", None) or (
            pathlib.Path(getattr(main, "__file__", None) or "").stem
        )
    if not all(part.isidentifier() and not keyword.iskeyword(part) for part in module.split(".")):
        return None
    return SweepCall(
        module,
        name,
        tuple(tools_from),
        tuple(option for option, used in options.items() if used),
        None if include is None else frozenset(include),
    )


def _script_name() -> str:
    """The script running outside pytest (``python tests/manual/sweep.py``): its path
    relative to the working directory, or its file name when it's elsewhere, so the same
    script has the same name on every run and no home folder is written. Empty for
    ``python -c`` and an interactive session."""
    argv0 = sys.argv[0] if sys.argv else ""
    if not argv0 or argv0 == "-c" or argv0.startswith("-"):
        return ""
    path = pathlib.Path(argv0)
    try:
        return str(path.resolve().relative_to(pathlib.Path.cwd().resolve()))
    except ValueError:
        return path.name


_DEFAULT_SWEEP_TIMEOUT = 120.0

#: The sweep options that make two sweeps in one test different sweeps.
_IDENTITY_OPTIONS = (
    "timeout",
    "session",
    "tools",
    "max_tools",
    "include",
    "tools_from",
    "tools_catch_errors",
    "output_tools",
    "extra_tool_args",
    "slow_tool",
    "side_effects",
    "loop_cap",
    "max_model_calls",
    "over_budget",
    "followup",
    "text_reply",
    "overrides",
)


_UNMATCHABLE_OPTIONS = (
    "Cannot compare these sweep settings safely. Use the same AGENTPROBE_REPORT_KEY "
    "for both runs and JSON-compatible values for tool settings."
)


def _identity_value(value: Any) -> Any:
    """Preserve nested argument order in arrays and prevent JSON key coercion."""
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise TypeError("expected string keys")
        return {k: _identity_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_identity_value(v) for v in value]
    return value


def _is_default(name: str, value: Any) -> bool:
    default = inspect.signature(sweep).parameters[name].default
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        # An empty include= or tools= asks for none of them, unlike leaving it out.
        return not value and not default and name not in ("include", "tools")
    return value is None if default is None else bool(value == default)


def _sweep_signature(question: str, kwargs: Mapping[str, Any]) -> tuple[str, str] | None:
    """Stable options, or None when these inputs cannot be safely compared."""
    options: dict[str, Any] = {}
    try:
        for name in _IDENTITY_OPTIONS:
            if name not in kwargs:
                continue
            value = kwargs[name]
            if _is_default(name, value):
                continue  # passed or left out, it's the same sweep
            if name == "timeout":
                # The CLI supplies the default explicitly, while Python callers can omit it.
                value = float(value)
                if value == _DEFAULT_SWEEP_TIMEOUT:
                    continue
            elif name == "slow_tool":
                # Match the seconds used by _slow_targets without coercing tool arguments.
                if isinstance(value, Mapping):
                    value = {tool: float(delay) for tool, delay in value.items()}
                else:
                    value = float(value)
            elif isinstance(value, Mapping):
                # A public hash of private arguments or error messages may be guessable.
                if value and name in ("overrides", "tools_catch_errors") and not _report_key():
                    return None
                value = _identity_value(value)
            elif isinstance(value, (list, tuple, set, frozenset)):
                # Text for anything else could hold a memory address, new in every run.
                if not all(isinstance(v, str) for v in value):
                    return None
                value = sorted(value)
            options[name] = value
        return question, json.dumps(options, sort_keys=True, allow_nan=False)
    except Exception:
        # An opaque setting must not prevent saving or match another by type alone.
        return None


#: Where a pytest node ID's parameters start: a ``[`` right after the test's name (the
#: part after the first ``::``). Parameter IDs may themselves contain ``::`` or ``[``,
#: so the ID is never split on ``::`` first; a ``[`` in a file path doesn't count.
_PARAMS = re.compile(r"::[^\[\]:]+\[")


def _parametrized(nodeid: str | None) -> bool:
    return bool(nodeid) and _PARAMS.search(str(nodeid)) is not None


def _without_params(nodeid: str) -> str:
    m = _PARAMS.search(nodeid)
    return nodeid[: m.end() - 1] if m else nodeid


def _test_id(shown: str, nodeid: str | None, signature: tuple[str, str] = ("", "")) -> str:
    """An opaque identity for one sweep in one test case, the same on every run, so its
    report is matched with itself across runs: never by order or position.

    With ``AGENTPROBE_REPORT_KEY`` set (the GitHub Action sets a random one per job), it's a
    hash of the full test ID, the sweep's question and its options, keyed with it: stable
    when parameters or sweeps are reordered, and meaningless outside that job. Without a
    key, a parametrized test has none (positions shift when cases are reordered, and an
    unkeyed hash of a parameter value could be guessed); another test is identified by its
    name and the sweep's options (not the question, which may be private). Empty means the
    report can't be matched safely, and ``compare`` refuses it."""
    import hashlib
    import hmac

    question, options = signature
    key = _report_key()
    if key and nodeid:
        text = "\x00".join((nodeid, question, options))
        return hmac.new(key.encode(), text.encode(), hashlib.sha256).hexdigest()[:32]
    if not shown or _parametrized(nodeid) or "[" in shown:
        return ""
    return hashlib.sha256("\x00".join((shown, options)).encode()).hexdigest()[:32]


def _key_id() -> str:
    """A fingerprint of ``AGENTPROBE_REPORT_KEY`` (empty without one): equal for reports
    made with the same key, and useless for finding the key."""
    import hashlib
    import hmac

    key = _report_key()
    if not key:
        return ""
    return hmac.new(key.encode(), b"agentprobe report key id", hashlib.sha256).hexdigest()[:12]


def _private_opener(path: str, flags: int) -> int:
    return os.open(path, flags, 0o600)


def _save_in(
    report: SweepReport, folder: str, signature: tuple[str, str] | None = ("", "")
) -> pathlib.Path:
    """Save *report* in *folder*. No parameter value of the test is written anywhere: the
    ``label`` shows parameters as positions (``test_chat[customer#0]``), and the file is
    named by the report's ``test_id`` (see :func:`_test_id`). A second report with the same
    identity (two sweeps in one test with the same question and options) can't be told
    apart from the first: it's saved with ``-2``, ``-3`` and an empty ``test_id``, so
    ``compare`` refuses it rather than pairing by order. Files are created exclusively, so
    none is overwritten."""
    import hashlib

    shown, nodeid = _current_test()
    report.label = shown
    if signature is None:
        report.test_id = ""
        report.notes.append(_UNMATCHABLE_OPTIONS)
    else:
        report.test_id = _test_id(shown, nodeid, signature)
    report.key_id = _key_id()
    stem = report.test_id[:16] or (
        "p" + hashlib.sha256(shown.encode()).hexdigest()[:15] if shown else "sweep"
    )
    try:
        pathlib.Path(folder).mkdir(parents=True, exist_ok=True)
        for n in range(1, 10_000):
            path = pathlib.Path(folder) / (f"{stem}.json" if n == 1 else f"{stem}-{n}.json")
            if n > 1:
                report.test_id = ""  # same identity as an earlier report: can't be matched
            text = json.dumps(report.to_dict(), indent=2, ensure_ascii=False) + "\n"
            try:
                # Autosaves must be exclusive across workers, never replacements.
                with open(path, "x", encoding="utf-8", opener=_private_opener) as f:
                    f.write(text)
                return path
            except FileExistsError:
                continue
        raise ProbeError(f"AGENTPROBE_REPORT_DIR: too many reports named {stem}")
    except OSError as e:
        raise ProbeError(f"AGENTPROBE_REPORT_DIR: can't save the report: {exc_text(e)}") from e


@_autosave
def sweep(
    agent: Callable[..., Any],
    question: str,
    *,
    tools: Sequence[str] | None = None,
    max_tools: int = 5,
    max_model_calls: int = 25,
    over_budget: str = "warn",
    loop_cap: int = 60,
    session: str | None = None,
    followup: bool = True,
    timeout: float = _DEFAULT_SWEEP_TIMEOUT,
    overrides: dict[str, dict[str, Any]] | None = None,
    text_reply: str | None = None,
    tools_from: Sequence[str] = (),
    include: Sequence[str] | None = None,
    tools_catch_errors: Mapping[str, str | Mapping[str, str]] | None = None,
    slow_tool: float | Mapping[str, float] | None = None,
    output_tools: Sequence[str] = (),
    extra_tool_args: Sequence[str] = (),
    side_effects: Sequence[str] | Mapping[str, str | None] = (),
) -> SweepReport:
    """Run *agent* (``agent(question)``, sync or async) through the standard failures.

    Tools: a scenario that would run a tool runs only if a stub covers that tool (a
    LangChain tool instance, or an entry of ``tools_from``); others are reported as not
    tested, and never executed. If a tool result ever reaches the model without going
    through a stub, or a run doesn't finish within *timeout*, the sweep stops.

    ``session``: the name of the agent's session parameter; found automatically when it
    is one of ``session_id``, ``session``, ``thread_id``, ``conversation_id`` (pass ""
    to disable). With a session, each scenario also asks a follow-up question in the
    same session and checks it reaches the model and gets its own answer.
    ``overrides``: argument values to use instead of the generated ones, per tool or
    structured-output schema name (e.g. a router's ``{"RouterSchema": {"route": "respond"}}``).
    ``output_tools``: names of functions a request forces (``tool_choice``) that are output
    schemas, with no code behind them, such as pydantic-ai's ``final_result``. The sweep never
    calls a forced function it can't trace to a stub, since its real code could run; a name
    declared here is filled like a structured-output schema instead (values from
    ``overrides``). Declaring a name is your word that calling it runs no code: the sweep
    will call it. A name that is a ``tools_from`` entry or a LangChain tool the sweep found
    has code, and raises ``ProbeError``. *Since 1.11.*
    ``extra_tool_args``: argument names the app adds to every tool's schema and removes
    before calling the tool, such as a ``"thought"`` field some frameworks ask the model to
    fill. A ``tools_from`` function's binding normally has to name exactly the function's
    parameters; with this, the declared names are left out of that comparison, so the
    sweep scripts calls to it (with a value for each declared field). Every parameter of
    the function must still be in the schema, and a name the function takes itself is
    compared as usual. Declaring a name is your word that the app removes it: a tool that
    receives it fails as it would in production. *Since 1.12.*

    ``text_reply``: what the model says to requests that have no tools bound, such as a
    router that expects a label (default: a generic reply).
    ``tools_from``: tool registries to stub, as ``"module:attribute"`` (a dict of
    ``{name: function}``, a list, or one function): needed for tools that aren't
    LangChain tool instances, typically with the OpenAI SDK.
    ``max_model_calls``: more than this in the stuck-model scenario is a warning, or a
    failure with ``over_budget="fail"`` (to hold the app to its own limit in CI);
    ``loop_cap``: the sweep stops answering after this many calls, and reaching it is a
    failure (the app has no limit of its own below it).
    ``include``: run only these scenario kinds (see :data:`SCENARIO_KINDS`), e.g.
    ``include=["stuck"]`` to keep one finding as a regression test. Failures still fail.
    A requested kind that can't be exercised (or doesn't apply to this agent) is reported
    as not tested, so ``assert_ok()`` fails instead of passing on a scenario that never ran.
    The exception is a raise scenario for a fault declared in ``tools_catch_errors``: it
    stays not applicable when that tool's declared error-message scenarios ran instead.
    An unknown kind or an empty list raises :class:`~agentprobe.errors.ProbeError`.
    ``tools_catch_errors``: tools that return an error message instead of raising, each
    with the message it returns, e.g. ``{"search": "(search failed: 503)"}``. This is your
    declaration; the sweep can't verify it. A tool that catches only some faults maps
    each fault it catches to its message, e.g. ``{"geocode": {"error": "Geocoding failed."}}``
    (faults: ``"error"``, ``"timeout"``, ``"rate_limit"``, and ``"disconnect"`` for an MCP
    tool); the faults it doesn't name still
    raise. For declared faults the raise scenarios don't apply. Instead, the tool returns
    each declared message in place of its own code, once (the model retries, and the
    retry succeeds) and then on every call. Each result must reach the model under its
    tool-call ID in the next request. These scenarios are named
    "simulated error response, declared", and passing them doesn't show that the tool
    handles its own errors.
    ``slow_tool``: opt in to the slow-tool scenario, which takes real time. A number is
    the seconds the first tool whose normal call works takes before it returns its
    usual result; ``{"search": 35}`` picks the tools. Pick a delay just past your app's
    quiet intervals (an SSE keepalive, a proxy's idle timeout) and below your own tool
    deadline. The tool's measured time is in the result. It fails when the result never
    reaches the model and the user gets no reply, or when the request ends with an
    exception; a reply that didn't wait for the result is a warning.
    ``side_effects``: tools that act on the outside world, such as a charge, a refund or an
    email, e.g. ``["refund"]``. For each one the sweep plays a lost reply: the first call
    counts as having gone through, but the app gets a timeout. It fails when the app then
    runs the action again. A service that ignores a repeated idempotency key makes that
    safe: name the argument that carries it, ``{"refund": "idempotency_key"}``, and attempts
    with the same key count as one effect. The sweep counts calls to its stub; it doesn't see
    the real service, or a key the tool makes up inside its own code. It's about what the
    *app* repeats: a real model that asks for the action again after reading the timeout isn't
    covered. Tools you don't name are never judged. *Since 1.13.*
    """
    wanted = _wanted_kinds(include)
    declared = _declared_errors(tools_catch_errors)
    slow = _slow_targets(slow_tool, wanted, timeout, include is not None)
    acting = _side_effects(side_effects, wanted)
    if isinstance(output_tools, str) or not all(isinstance(n, str) and n for n in output_tools):
        raise ProbeError(
            "output_tools takes a list of function names, e.g. output_tools=['final_result']"
        )
    if isinstance(extra_tool_args, str) or not all(
        isinstance(n, str) and n for n in extra_tool_args
    ):
        raise ProbeError(
            "extra_tool_args takes a list of argument names, e.g. extra_tool_args=['thought']"
        )
    for option, number, least in (
        ("max_tools", max_tools, 0),
        ("max_model_calls", max_model_calls, 1),
        ("loop_cap", loop_cap, 1),
    ):
        if isinstance(number, bool) or not isinstance(number, int) or number < least:
            raise ProbeError(f"{option} takes a whole number, {least} or more, got {number!r}")
    if over_budget not in ("warn", "fail"):
        raise ProbeError(f'over_budget is "warn" or "fail", got {over_budget!r}')
    runner = _Runner(agent, question, _session_param(agent, session), followup, timeout, tools_from)
    if extra_tool_args:
        runner.check_registry_bindings()
    report = SweepReport(tools=[])
    if not _is_pytest():
        report._call = _sweep_call(
            agent,
            tools_from,
            include,
            {
                "tools": tools is not None,
                "max_tools": max_tools != 5,
                "max_model_calls": max_model_calls != 25,
                "over_budget": over_budget != "warn",
                "loop_cap": loop_cap != 60,
                "session": session is not None,
                "followup": not followup,
                "timeout": timeout != _DEFAULT_SWEEP_TIMEOUT,
                "overrides": bool(overrides),
                "text_reply": text_reply is not None,
                "tools_catch_errors": bool(tools_catch_errors),
                "slow_tool": slow_tool is not None,
                "output_tools": bool(output_tools),
                "extra_tool_args": bool(extra_tool_args),
                "side_effects": bool(side_effects),
            },
        )
    report._faults_asked = bool(wanted & {*_RAISING_KINDS, "tool_error_reply"})
    report._faulted = []
    runner.find_other_references()

    def policy(kind: str, calls: Sequence[tuple[str, dict[str, Any]]] = (), **kw: Any) -> _Policy:
        pol = _Policy(
            kind,
            calls,
            overrides=overrides,
            text_reply=text_reply,
            output_tools=output_tools,
            extra_tool_args=extra_tool_args,
            **kw,
        )
        # Known before the run (each run sets it again), so planning a scenario can ask
        # which arguments a tool's own function takes.
        pol.registry = runner.registry_functions()
        pol.elsewhere = runner.elsewhere
        return pol

    shape: _reply.Shape | None = None  # set from the fault-free run, below
    plain: Any = None

    def execute(pol: _Policy, rules: Callable[[Any], None] | None = None) -> _Run:
        """Run one scenario; stop the sweep if it didn't finish."""

        def late(result: Any) -> bool:
            return result is not None and (result.still_running or result.deadline_exceeded)

        def note_refusals(past: Mapping[str, str]) -> None:
            for how, note in _KEPT_NOTES.items():
                if tools := sorted(tool for tool in past if past[tool] == how):
                    note = note.format(tools=_and(tools))
                    if note not in report.notes:
                        report.notes.append(note)

        try:
            run = runner.run(pol, rules)
        except _LoopTimeout as exc:
            followup_hung = exc.followup
            running = True
            stopped = None
            past = exc.kept
            note_refusals(past)
        else:
            past = run.kept | run.followup_kept
            note_refusals(past)
            followup_hung = late(run.followup)
            if not late(run.first) and not followup_hung:
                run.shape, run.plain = shape, plain
                return run
            running = (run.followup if followup_hung else run.first).still_running
            stopped = run

        which = "the follow-up question's turn" if followup_hung else "the run"
        if running:
            what = f"was still running after {timeout:g} s"
            after = "later model and tool calls from it are refused"
        else:
            what = f"didn't finish within {timeout:g} s and was cancelled"
            after = "the sweep stopped there"
        detail = f"{which} {what} (scenario: {_scenario_label(pol)}); {after}"
        report.results.append(
            ScenarioResult(
                "the run didn't finish",
                # A retry of a call the sweep refused may be all that took so long.
                "untested" if past else "fail",
                f"{_kept_detail(past)}, and {detail}" if past else detail,
                model_calls=pol.first_requests,
                tool_calls=len(stopped.first.calls) if stopped is not None else 0,
                kind="hang",
                causes=[] if past else ["hang"],
            )
        )
        raise _Stop(stopped)

    try:
        discovery = execute(policy("reply"))
    except _Stop:
        report.notes.append("the sweep stopped: the agent didn't finish its first, fault-free run.")
        return report
    from agentprobe._intercept import SERVED

    def refused_baseline() -> SweepReport:
        """The sweep's own refusal ended the first run: no evidence about the app."""
        report.results.append(
            _result(
                "no faults (plain reply)", discovery, kind="baseline", status="untested", detail=""
            )
        )
        return report

    if discovery.policy.requests == 0:
        if discovery.kept:
            return refused_baseline()
        result = _REDACTOR.text(_exc(discovery.first) or repr(discovery.first._shown_answer()))
        if discovery.refused:
            raise ProbeError(
                f"the agent asked {_and(discovery.refused)} for a reply, which the sweep "
                "doesn't intercept, so there was nothing to script. Those requests were "
                f"refused, not sent to the real provider. The sweep intercepts {SERVED}. "
                f"(result: {result})"
            )
        exc = getattr(discovery.first, "exception", None)
        if exc is not None:
            if _needs_main_thread(exc):
                raise ProbeError(
                    f"the agent raised {result} before any model request the sweep intercepts "
                    f"({SERVED}). The sweep runs the agent in a worker thread so it can stop "
                    "waiting on a run that hangs, and this app needs Python's main thread "
                    "(for example, it calls signal.signal() or loop.add_signal_handler())."
                )
            raise ProbeError(
                f"the agent raised {result} before any model request the sweep intercepts "
                f"({SERVED}), "
                "so there was nothing to script. Check that TARGET answers a question as "
                "called (one question argument, plus a session ID if it takes one), and that "
                "the agent calls one of those models"
            )
        raise ProbeError(
            f"the agent never called a chat model the sweep intercepts ({SERVED}), so there "
            f"was nothing to script. Check that the agent ran (result: {result})"
        )
    if discovery.policy.forced_without_finish:
        forced = discovery.policy.forced_names
        report.notes.append(
            'the agent forces a tool call (tool_choice="any" or "required") and binds no '
            "finishing tool the sweep can call safely: it answered those requests in text, "
            "which a real model wouldn't, so the agent's normal way of ending a turn (an "
            "output schema, say) wasn't exercised. The sweep never calls a tool it doesn't "
            "stub, since its real code could run."
            # Without tools, the no-tools note below carries the hint.
            + (
                f" {_forced_hint(forced, discovery.policy.forced_code)}"
                if forced and discovery.policy.schemas
                else ""
            )
        )
    if discovery.refused:
        report.notes.append(
            f"the agent also asked {_and(discovery.refused)} for replies, which the sweep "
            "doesn't intercept: those requests were refused, not sent, so what the agent "
            "does with their replies wasn't tested."
        )
    schemas = discovery.policy.schemas
    if extra_tool_args:
        schema_fields = {k for s in schemas.values() for k in (s.get("properties") or {})}
        unbound_extra = [n for n in dict.fromkeys(extra_tool_args) if n not in schema_fields]
        if unbound_extra:
            report.notes.append(
                f"extra_tool_args names {_and([repr(n) for n in unbound_extra])}, which no tool "
                "schema the agent bound has, so declaring it changed nothing: check the "
                "spelling against the schema the report names."
            )

    def args_for(name: str) -> dict[str, Any]:
        base = _with_extras(schemas[name], example_args(schemas[name]), frozenset(extra_tool_args))
        return {**base, **(overrides or {}).get(name, {})}

    # Declared output schemas aren't tools: no code runs behind them, so no tool scenarios.
    offered = [n for n in schemas if (tools is None or n in tools) and n not in output_tools]
    # A declared name with code behind it, whether or not a request forced it: refused, so
    # declaring a real tool can never quietly drop it from the tools that are tested.
    conflicts = sorted(discovery.policy.output_conflicts | (set(output_tools) & discovery.code))
    if conflicts:
        raise ProbeError(
            f"output_tools names {_and([repr(n) for n in conflicts])}, which "
            f"{'is a tool' if len(conflicts) == 1 else 'are tools'} with code (a tools_from "
            "entry or a LangChain tool the sweep found): the sweep never calls a tool's real "
            "code, so it can't be declared an output schema. Remove it from output_tools="
        )
    unbound = [n for n in output_tools if n not in discovery.policy.output_seen]
    if unbound:
        bound = list(dict.fromkeys([*schemas, *sorted(discovery.policy.forced_names)]))
        report.notes.append(
            f"output_tools names {_and([repr(n) for n in unbound])}, which no request in the "
            "fault-free run bound, so it had no effect (check the name: the schema the "
            "agent binds is named in the request; it bound "
            f"{_and(_some(bound)) or 'none'})."
        )
    custom_tools = discovery.policy.custom_tools
    selected_custom = [n for n in (tools or []) if n in custom_tools]
    missing = [n for n in (tools or []) if n not in schemas and n not in custom_tools]
    if missing and (offered or selected_custom):
        # Some named tools were found and some weren't: a misspelled name would otherwise
        # quietly shrink the sweep. (None found at all is reported below.)
        all_offered = [*schemas, *sorted(custom_tools - set(schemas))]
        raise ProbeError(
            f"tools= names {_and([repr(n) for n in missing])}, which the agent didn't offer "
            f"the model; it offers: {_and(all_offered) or 'none'}"
        )
    names = offered[:max_tools]
    report.tools = names
    report.untested_tools = offered[max_tools:]
    if report.untested_tools:
        report.notes.append(
            f"{_and(report.untested_tools)} {'was' if len(report.untested_tools) == 1 else 'were'}"
            f" not tested: the sweep tests the first max_tools={max_tools} tools the agent "
            f"offers. Raise max_tools= (the agent offers {len(offered)}) or name the tools to "
            "test in tools=."
        )
    mcp = _mcp_faults(report, [n for n in names if discovery.policy.mcp.get(n)])
    unknown = [n for n in declared if n not in names]
    if unknown:
        raise ProbeError(
            f"tools_catch_errors names {_and(sorted(unknown))}, which the sweep doesn't test; "
            f"its tools are: {_and(names) or 'none'}" + _beyond_hint(unknown, schemas, max_tools)
        )
    unknown = [n for n in slow if n not in names] if isinstance(slow, dict) else []
    if unknown:
        raise ProbeError(
            f"slow_tool names {_and(sorted(unknown))}, which the sweep doesn't test; "
            f"its tools are: {_and(names) or 'none'}" + _beyond_hint(unknown, schemas, max_tools)
        )
    unknown = [n for n in acting if n not in names]
    if unknown:
        raise ProbeError(
            f"side_effects names {_and(sorted(unknown))}, which the sweep doesn't test; "
            f"its tools are: {_and(names) or 'none'}" + _beyond_hint(unknown, schemas, max_tools)
        )
    for tool in [t for t in declared if t not in mcp]:
        if isinstance((tools_catch_errors or {}).get(tool), Mapping) and (
            "disconnect" in declared[tool]
        ):
            raise ProbeError(
                f"tools_catch_errors[{tool!r}] names 'disconnect', but {tool} isn't an MCP tool "
                "(made by langchain-mcp-adapters): it has no server connection to lose"
            )
        declared[tool].pop("disconnect", None)  # one message for every fault it can have
    if declared:
        partial = [
            f"{t} for {_and([_FAULT_WORDS[_DECLARABLE[f]] for f in faults])} only"
            for t, faults in sorted(declared.items())
            if len(faults) < len(_faults_of(t, mcp))
        ]
        report.notes.append(
            f"tools_catch_errors: {_and(sorted(declared))} declared to return an error message "
            "instead of raising"
            + (f" ({'; '.join(partial)})" if partial else "")
            + ". Not verified: scenarios marked "
            f'"{SIMULATED}" return that message in place of the tool, and the raise '
            "scenarios for declared faults don't apply."
        )
    if not schemas:
        report.notes.append(_no_tools_note(discovery.policy))
    elif not names and not any(n in custom_tools for n in (tools or [])):
        report.notes.append(
            f"none of the requested tools were found; the model was offered: {_and(list(schemas))}"
        )
    if schemas and discovery.policy.custom_tools:
        report.notes.append(_custom_tools_sentence(discovery.policy.custom_tools))
    base_exc = _exc(discovery.first)
    if discovery.kept and (base_exc or _empty_answer(discovery.first)):
        return refused_baseline()
    if base_exc:
        report.results.append(
            ScenarioResult(
                "no faults (plain reply)",
                "fail",
                f"the agent fails even without faults: {base_exc}"
                + (
                    ". No request was intercepted on the first turn. Check that the "
                    f"agent calls one of {SERVED}."
                    if discovery.policy.first_requests == 0
                    else ""
                ),
                model_calls=discovery.policy.first_requests,
                kind="baseline",
                error=base_exc,
                causes=["baseline"],
            )
        )
        return report
    if unread := _unread_stream(discovery.first) or _unread_object(discovery.first):
        report.results.append(
            ScenarioResult(
                "no faults (plain reply)",
                "untested",
                f"the sweep can't see the reply, so it ran no other scenario: {unread}",
                model_calls=discovery.policy.first_requests,
                kind="baseline",
            )
        )
        return report
    if _empty_answer(discovery.first):
        report.results.append(
            ScenarioResult(
                "no faults (plain reply)",
                "fail",
                "the agent's reply is empty even without faults: does the entry point return "
                "the reply (for a streaming route, the text it streamed)?",
                model_calls=discovery.policy.first_requests,
                kind="baseline",
                causes=["empty_answer"],
            )
        )
        return report
    expected = discovery.policy.text_reply or REPLY
    answer = getattr(discovery.first, "answer", None)
    shape, plain = _reply.shape_of(discovery.first, expected), discovery.first
    # Shown as reports show it: binary content by type and size.
    shown_answer = getattr(discovery.first, "_shown_answer", None)
    shown = shown_answer() if callable(shown_answer) else answer
    swapped = (
        isinstance(answer, str)
        and not _says(answer, expected)
        and shape is None
        and not discovery.policy.issued  # not a forced finishing call's own output
    )
    report.results.append(
        _result(
            "no faults (plain reply)",
            discovery,
            kind="baseline",
            status="warn" if swapped else "pass",
            detail=(
                "the agent replied, but not with the model's answer: the app replaced it "
                f"(with a canned or error message?): {_REDACTOR.text(str(shown))[:120]!r}"
                if swapped
                else "replied"
            ),
        )
    )

    runner.find_other_references()  # again: the app may have set itself up in its first run
    stubbed = discovery.covered - set(runner.elsewhere)
    covered = [n for n in names if n in stubbed]
    # Tools bound where a batch can come back first: the two-call scenario uses the first.
    covered.sort(key=lambda n: n not in discovery.policy.parallel_ok)
    uncovered = [n for n in names if n not in stubbed]
    if not wanted & _PER_TOOL_KINDS:
        # A targeted sweep that runs no per-tool scenario doesn't need every tool stubbed;
        # scenarios that need one stubbed tool (batch, stuck, invalid arguments) report
        # their own gap. No tool runs unstubbed either way.
        uncovered = []
    for tool in uncovered:
        report.results.append(
            ScenarioResult(
                f"{tool}: all tool scenarios",
                "untested",
                _elsewhere_detail(runner.elsewhere[tool])
                if tool in runner.elsewhere
                else "not run: no stub covers this tool (it isn't a LangChain tool instance the "
                "sweep found). Register it with tools_from=['module:REGISTRY'] to test it, or, "
                "if it's an output schema with no code behind it, declare it in output_tools=",
                kind="normal_call",
                tool=tool,
            )
        )
    if wanted & _PER_TOOL_KINDS:
        for tool in sorted(discovery.policy.custom_tools):
            if tools is not None and tool not in tools:
                continue
            report.results.append(
                ScenarioResult(
                    f"{tool}: all tool scenarios",
                    "untested",
                    _custom_tools_sentence({tool}),
                    kind="normal_call",
                    tool=tool,
                )
            )
    if uncovered and not tools_from and (discovery.policy.models <= _SDK_MODELS):
        report.notes.append(
            "the agent calls its model's SDK directly, so its tools are plain functions. Tools "
            "no stub covers were not run. Pass tools_from=['my_app.tools:TOOLS'] (the dict or "
            "list the agent looks its tools up in) to test them."
        )

    # (tool, fault) pairs whose declared error message was actually returned to the agent.
    replaced: set[tuple[str, str]] = set()
    # Tools whose every normal call raised with nothing injected (see _tool_scenarios).
    unusable: set[str] = set()
    try:
        _tool_scenarios(
            report,
            execute,
            policy,
            covered,
            args_for,
            wanted,
            declared,
            replaced,
            slow,
            unusable,
            mcp,
            acting,
        )
        _model_scenarios(
            report,
            execute,
            policy,
            names,
            covered,
            schemas,
            args_for,
            loop_cap,
            max_model_calls,
            wanted,
            over_budget,
            declared,
            unusable,
            mcp,
        )
        if "stopped_request" in wanted:
            usable = sorted(t for t in covered if t not in unusable) or sorted(covered)
            _stopped_scenario(
                report,
                execute,
                policy,
                agent,
                usable,
                args_for,
                runner.followup,
                include is not None,
                timeout,
            )
    except _Stop:
        report.notes.append(
            "the sweep stopped early; scenarios after the stop didn't run (see the first "
            "problem above)."
        )
    if include is not None:
        _require_requested(report, wanted, declared, replaced, acting)
    return report


__all__ = [
    "CAUSES",
    "SCENARIO_KINDS",
    "SIMULATED",
    "SWEEP_SCHEMA_VERSION",
    "ScenarioResult",
    "SweepCapReached",
    "SweepReport",
    "example_args",
    "sweep",
]


class _SweepModule(types.ModuleType):
    def __call__(self, *args: Any, **kwargs: Any) -> NoReturn:
        raise TypeError(
            "'agentprobe.sweep' is a module, not the sweep() function; "
            "use `from agentprobe.sweep import sweep`."
        )


# They're defined in agentprobe._sweep; this is where they're imported from, and what a
# traceback or a pickle should name.
for _public in (ScenarioResult, SweepCapReached, SweepReport, example_args):
    _public.__module__ = "agentprobe.sweep"

_registered_module = sys.modules.get(__name__)
if _registered_module is not None and _registered_module.__dict__ is globals():
    _registered_module.__class__ = _SweepModule
