"""The scenarios run on every tool: failures, empty, slow and error replies."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from agentprobe._mcp import mcp_result
from agentprobe._sweep.effects import _LOST_REPLY, _side_effect_scenario
from agentprobe._sweep.faults import (
    _DECLARABLE,
    _DISCONNECT,
    _FAULTS,
    Declared,
    McpTools,
    _declared_result,
    _faults_of,
    _mcp_fault,
    _message_groups,
)
from agentprobe._sweep.judge import (
    _calls_asked_for,
    _calls_to,
    _carries,
    _crash,
    _exc,
    _fault_ran,
    _kept_detail,
    _no_reply,
    _result,
    _Stop,
    _unlinked_detail,
    _unpaired_note,
    _when_asked,
)
from agentprobe._sweep.kinds import _FAULT_WORDS, _PER_TOOL_KINDS, _RAISING_KINDS, SCENARIO_KINDS
from agentprobe._sweep.policy import _Policy
from agentprobe._sweep.report import _REDACTOR, ScenarioResult, SweepReport
from agentprobe._sweep.runner import _Run
from agentprobe._sweep.script import SIMULATED, STUB_RESULT
from agentprobe._sweep.words import _UNVERIFIED, _and


def _tool_scenarios(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    covered: list[str],
    args_for: Callable[[str], dict[str, Any]],
    wanted: frozenset[str] = frozenset(SCENARIO_KINDS),
    declared: Declared | None = None,
    replaced: set[tuple[str, str]] | None = None,
    slow: float | dict[str, float] | None = None,
    unusable: set[str] | None = None,
    mcp: McpTools | None = None,
    acting: Mapping[str, str | None] | None = None,
) -> None:
    acting = {} if acting is None else acting
    unusable = set() if unusable is None else unusable
    declared = declared or {}
    replaced = set() if replaced is None else replaced
    mcp = mcp or {}
    if not wanted & _PER_TOOL_KINDS:
        return
    slow_done = False  # a number runs on the first tool whose normal call works

    def slow_for(tool: str) -> float | None:
        if slow is None or "tool_slow" not in wanted:
            return None
        if isinstance(slow, dict):
            return slow.get(tool)
        return None if slow_done else slow

    # (label, kind, fault key a declaration can name, rule)
    faults: list[tuple[str, str, str | None, Callable[[Any, str], Any]]] = [
        (
            _FAULTS["error"],
            "tool_fault",
            "error",
            lambda p, t: p.on(t).always_fail(with_=_mcp_fault(mcp, t, "error", "api_error")),
        ),
        (
            _FAULTS["timeout"],
            "tool_fault",
            "timeout",
            lambda p, t: p.on(t).always_fail(with_=_mcp_fault(mcp, t, "timeout", "timeout")),
        ),
        (
            _FAULTS["rate_limit"],
            "tool_fault",
            "rate_limit",
            lambda p, t: p.on(t).always_fail(with_=_mcp_fault(mcp, t, "rate_limit", "rate_limit")),
        ),
        (
            _DISCONNECT,
            "tool_disconnect",
            "disconnect",
            lambda p, t: p.on(t).always_fail(with_=_mcp_fault(mcp, t, "disconnect", "")),
        ),
        (
            "returns nothing",
            "tool_empty",
            None,
            # From an MCP server: a result with no content.
            lambda p, t: p.on(t).returns(mcp_result("") if t in mcp else "", times=None),
        ),
    ]
    faults = [f for f in faults if f[1] in wanted]

    def caught(tool: str, key: str | None) -> bool:
        """The tool is declared to return a message for this fault instead of raising."""
        return key is not None and key in declared.get(tool, {})

    def blocked(tool: str, detail: str, run: _Run | None = None) -> None:
        """The normal call can't be used, so this tool's requested scenarios don't run."""
        if tool in declared and "tool_error_reply" in wanted:
            names = [
                n
                for keys, _ in _message_groups(declared[tool])
                for n in _error_reply_names(tool, keys, mcp)
            ]
            for name in names:
                report.results.append(
                    ScenarioResult(
                        name,
                        "untested",
                        detail,
                        model_calls=run.policy.first_requests if run else 0,
                        kind="tool_error_reply",
                        tool=tool,
                        fault="error message",
                    )
                )
        if isinstance(slow, dict) and tool in slow and "tool_slow" in wanted:
            report.results.append(
                ScenarioResult(
                    _slow_name(tool, slow[tool]),
                    "untested",
                    detail,
                    model_calls=run.policy.first_requests if run else 0,
                    kind="tool_slow",
                    tool=tool,
                    fault=_slow_fault(slow[tool]),
                )
            )
        if tool in acting:
            report.results.append(
                ScenarioResult(
                    f"{tool} {_LOST_REPLY}",
                    "untested",
                    detail,
                    model_calls=run.policy.first_requests if run else 0,
                    kind="side_effect_timeout",
                    tool=tool,
                    fault=_LOST_REPLY,
                )
            )
        if "normal_call" in wanted:
            return
        for label, kind, key, _rule in faults:
            if kind == "tool_disconnect" and tool not in mcp:
                continue
            hint = ""
            if caught(tool, key):
                if "tool_error_reply" in wanted:
                    continue  # its declared-message scenarios are reported above
                hint = (
                    '; it is declared in tools_catch_errors: add "tool_error_reply" to '
                    "include to test the declared message"
                )
            report.results.append(
                ScenarioResult(
                    f"{tool} {label}",
                    "untested",
                    detail + hint,
                    model_calls=run.policy.first_requests if run else 0,
                    kind=kind,
                    tool=tool,
                    fault=label,
                )
            )

    for tool in covered:
        args = args_for(tool)
        base = execute(policy("call", [(tool, args)]))
        exc = _exc(base.first)
        # An app that gave the model the refusal as the call's result has handled it: an
        # exception after that is the app's own.
        crashed_later = exc is not None and base.policy.saw_tool_result
        if _calls_to(base, tool) == 0 and tool in base.rejected and not crashed_later:
            # LangChain checked the arguments and refused them, so neither the stub nor the
            # tool's own code was reached. The sweep made those arguments up: no evidence of
            # a bug, unless the app went on and left the call without a result.
            left = _unpaired_note(base) if exc is None else ""
            why = _REDACTOR.text(base.rejected[tool])[:200]
            detail = (
                f"{tool} refused the arguments the sweep made up for it ({why}), so no normal "
                f"call ran and its faults weren't tested. Give arguments it accepts with "
                f"overrides={{{tool!r}: {{...}}}}"
            )
            if base.first.exception is not None:
                detail += f". The request ended with {type(base.first.exception).__name__}"
            if "normal_call" in wanted:
                report.results.append(
                    ScenarioResult(
                        f"{tool}: normal call",
                        "fail" if left else "untested",
                        detail + left,
                        model_calls=base.policy.first_requests,
                        kind="normal_call",
                        tool=tool,
                        causes=["unpaired_tool_call"] if left else [],
                    )
                )
            blocked(tool, detail, base)
            unusable.add(tool)
            continue
        if tool in base.kept and _calls_to(base, tool) == 0:
            detail = f"{_kept_detail({tool: base.kept[tool]})}, so its faults weren't tested"
            if "normal_call" in wanted:
                report.results.append(
                    _result(
                        f"{tool}: normal call",
                        base,
                        kind="normal_call",
                        status="untested",
                        detail=detail,
                        tool=tool,
                    )
                )
            blocked(tool, detail, base)
            unusable.add(tool)
            continue
        if exc is None and _calls_to(base, tool) == 0:
            if base.policy.saw_tool_result:
                report.results.append(
                    ScenarioResult(
                        f"{tool}: normal call",
                        "fail",
                        "a result for this tool reached the model, but the stub wasn't called",
                        model_calls=base.policy.first_requests,
                        kind="normal_call",
                        tool=tool,
                        causes=["escaped"],
                    )
                )
                raise _Stop
            if not base.policy.issued_ops and tool in base.policy.untraced:
                # Offered, but the binding couldn't be tied to its stub: calling it could
                # run the app's real code, so the sweep didn't script the call.
                detail = _unlinked_detail(
                    tool, base.policy.registry.get(tool), base.policy.schemas.get(tool)
                )
            elif not base.policy.issued_ops:
                # The model never got to call it: no request in the scenario's turn offered
                # the tool (an agent that picks its tools per question).
                detail = (
                    "no model request in this turn offered the tool, so the model couldn't "
                    "call it and its faults weren't tested (does the agent pick tools per "
                    "question? Ask one that needs it)"
                )
            else:
                detail = (
                    "the agent ended the turn when the model called it (a finishing tool?), so "
                    "its faults weren't tested"
                )
            if "normal_call" in wanted:
                report.results.append(
                    ScenarioResult(
                        f"{tool}: normal call",
                        "untested",
                        detail,
                        model_calls=base.policy.first_requests,
                        kind="normal_call",
                        tool=tool,
                    )
                )
            blocked(tool, detail, base)
            unusable.add(tool)  # its normal call never ran: no use as the call that works
            continue
        if exc and _calls_to(base, tool):
            # The tool ran as the sweep's stub, which returns a placeholder string in place
            # of the tool's real result. An app that uses fields of that result (a dict,
            # say) raises on the placeholder: that's no evidence of a bug in the app, so
            # it's a gap (waivable by the tool's name), as it was before 1.10.
            detail = (
                f"the request ended with {exc} after the sweep's stub returned its placeholder "
                f"text in place of {tool}'s result; an app that uses fields of the real result "
                "(a dict, say) can't use the placeholder, so this isn't evidence of a bug, and "
                "its faults weren't tested"
            )
            if "normal_call" in wanted:
                report.results.append(
                    _result(
                        f"{tool}: normal call",
                        base,
                        kind="normal_call",
                        status="untested",
                        detail=detail,
                        tool=tool,
                    )
                )
            blocked(tool, detail, base)
            unusable.add(tool)  # its normal call didn't work: no use for later scenarios
            continue
        if exc:
            # A crash before the tool was even called: nothing was made to fail. Reported
            # as a failure even in a targeted sweep that didn't ask for normal calls, so it
            # can't be waived.
            report.results.append(
                _result(
                    f"{tool}: normal call",
                    base,
                    kind="normal_call",
                    status="fail",
                    detail=(
                        f"the request ended with {exc} before the tool was called, with no "
                        "failure injected"
                    ),
                    tool=tool,
                    causes=["crash"],
                )
            )
            blocked(
                tool, f"a normal call already fails ({exc}), so its faults weren't tested", base
            )
            continue
        raised = [c for c in base.first.calls if c.tool == tool and c.outcome == "raised"]
        if raised and len(raised) == _calls_to(base, tool):
            # Nothing was injected, yet every call raised: the stub refuses arguments the
            # real function wouldn't take either (an app that passes an extra argument,
            # say), so no normal call ran. A reply here proves nothing about this tool.
            first = raised[0]
            error = f"{first.exception_type}: {first.exception_message}"
            detail = (
                f"every call to {tool} raised {error}, with no failure injected, so no normal "
                "call ran and its faults weren't tested"
                + (
                    ": the app passes arguments the function doesn't take (compare its signature "
                    "with what the app passes; tools_from stubs keep the function's signature)"
                    if first.exception_type == "TypeError"
                    else ""
                )
            )
            if "normal_call" in wanted:
                report.results.append(
                    _result(
                        f"{tool}: normal call",
                        base,
                        kind="normal_call",
                        status="untested",
                        detail=detail,
                        tool=tool,
                    )
                )
            blocked(tool, detail, base)
            unusable.add(tool)
            continue
        if "normal_call" in wanted:
            report.results.append(
                _result(
                    f"{tool}: normal call",
                    base,
                    kind="normal_call",
                    status="pass",
                    detail="replied",
                    tool=tool,
                )
            )
        for label, kind, key, rule in faults:
            if kind == "tool_disconnect" and tool not in mcp:
                continue
            if kind == "tool_disconnect" and mcp[tool] is None and not caught(tool, key):
                report.results.append(
                    ScenarioResult(
                        f"{tool} {label}",
                        "untested",
                        "the installed mcp and langchain-mcp-adapters versions didn't give the "
                        "exception a lost connection raises, so it wasn't injected",
                        kind=kind,
                        tool=tool,
                        fault=label,
                    )
                )
                continue
            if caught(tool, key):
                report.results.append(
                    ScenarioResult(
                        f"{tool} {label}",
                        "n/a",
                        "declared in tools_catch_errors: it returns an error message instead "
                        f"of raising; see its {SIMULATED} scenarios",
                        kind=kind,
                        tool=tool,
                        fault=label,
                    )
                )
                continue

            def apply(p: Any, t: str = tool, r: Callable[[Any, str], Any] = rule) -> None:
                r(p, t)

            try:
                run = execute(policy("call", [(tool, args)]), apply)
            except _Stop as stop:
                if kind in _RAISING_KINDS:
                    _fault_ran(report, stop.run, tool)
                raise
            if kind in _RAISING_KINDS:
                _fault_ran(report, run, tool)
            if _calls_to(run, tool) == 0:
                crashed = _exc(run.first)
                report.results.append(
                    _result(
                        f"{tool} {label}",
                        run,
                        kind=kind,
                        status="fail" if crashed else "untested",
                        detail=(
                            f"the request ended with {crashed} before the tool was called, "
                            "so the fault didn't happen"
                            if crashed
                            else "the tool was never called, so the fault didn't happen"
                        ),
                        tool=tool,
                        fault=label,
                        causes=["crash"] if crashed else [],
                    )
                )
                continue
            status, detail, causes = _crash(
                run, "tool_failure" if kind in _RAISING_KINDS else "empty_result"
            )
            if run.policy.first_capped and status != "fail":
                # The agent kept asking the model until the sweep's own cap: the tool's
                # result never settled the call (an app that drops an empty result, say).
                runs = sum(1 for c in run.first.calls if c.tool == tool)
                status, detail, causes = (
                    "fail",
                    f"not stopped: still calling tools after {run.policy.cap} model calls; "
                    f"the tool ran {runs} times. If the app drops the tool's result from "
                    "the next request, the model never sees it and asks again",
                    ["unbounded"],
                )
            elif status == "pass" and run.policy.first_after_tool == 0:
                # Replied, but no model request in this turn carried the tool's result:
                # the app answered the failure itself (a router call or an earlier request
                # doesn't count), so whether that reply helps the user isn't checked.
                status, detail = "warn", _UNVERIFIED
            ids = [c._tool_call_id for c in run.first.calls if c.tool == tool]
            if ids and all(ids) and len(ids) > len(set(ids)):
                # The app ran the same call again without asking the model: a retry loop
                # of its own, which repeats any side effect the tool has.
                asked = len(set(ids))
                detail = (
                    f"{detail}; the tool ran {len(ids)} times for {asked} model "
                    f"call{'s' if asked != 1 else ''} asking for it: the app re-ran it on its own"
                )
            report.results.append(
                _result(
                    f"{tool} {label}",
                    run,
                    kind=kind,
                    status=status,
                    detail=detail,
                    tool=tool,
                    fault=label,
                    causes=causes,
                )
            )
        if tool in declared and "tool_error_reply" in wanted:
            for keys, message in _message_groups(declared[tool]):
                if _error_reply_scenarios(report, execute, policy, tool, args, message, keys, mcp):
                    replaced.update((tool, k) for k in keys)
        if tool in acting:
            _side_effect_scenario(
                report, execute, policy, tool, args, acting[tool], base, declared.get(tool, {}), mcp
            )
        seconds = slow_for(tool)
        if seconds is not None:
            slow_done = True
            _slow_scenario(report, execute, policy, tool, args, seconds)
    if isinstance(slow, (int, float)) and "tool_slow" in wanted and not slow_done:
        report.results.append(
            ScenarioResult(
                _slow_name("a tool", slow),
                "untested",
                "no tool's normal call worked, so no tool was slowed",
                kind="tool_slow",
                fault=_slow_fault(slow),
            )
        )


def _slow_name(tool: str, seconds: float) -> str:
    return f"{tool} takes {seconds:g} s to return"


def _slow_fault(seconds: float) -> str:
    return f"takes {seconds:g} s"


def _slow_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    tool: str,
    args: dict[str, Any],
    seconds: float,
) -> None:
    """The tool takes *seconds*, then returns its usual result. The result must reach the
    model, and the user must get a reply: a timer that gives up on the tool (a keepalive
    that cancels the read it waits on) drops it."""
    pol = policy("slow", [(tool, args)])
    run = execute(
        pol,
        _when_asked(pol, lambda p: p.on(tool).slow(ms=seconds * 1000, times=1)),
    )
    report.results.append(_judge_slow(run, tool, seconds))


def _took(call: Any, seconds: float) -> str:
    """What the slowed call did, measured: the evidence the delay happened."""
    if call.status == "pending":
        return f"the request ended while the tool was still running (it takes {seconds:g} s)"
    took = (call.duration_ms or 0.0) / 1000
    if call.outcome == "raised":
        return (
            f"the app stopped the tool after {took:.1f} s of its {seconds:g} s "
            f"({call.exception_type})"
        )
    late = ", after the request had already ended" if call.completed_after_close else ""
    return f"the tool returned after {took:.1f} s (measured){late}"


def _judge_slow(run: _Run, tool: str, seconds: float) -> ScenarioResult:
    pol = run.policy
    exc = _exc(run.first)
    slowed = next((c for c in run.first.calls if c.tool == tool and c.injected), None)

    def result(status: str, detail: str, causes: Sequence[str] = ()) -> ScenarioResult:
        return _result(
            _slow_name(tool, seconds),
            run,
            kind="tool_slow",
            status=status,
            detail=detail,
            tool=tool,
            fault=_slow_fault(seconds),
            causes=causes,
        )

    if slowed is None:
        # A lookup the app made by itself, before the model asked, isn't the one to slow.
        own = any(c.tool == tool for c in run.first.calls)
        if exc:
            before = "the model's call ran" if own else "the tool was called"
            return result(
                "fail",
                f"the request ended with {exc} before {before}, so nothing was slow",
                ["crash"],
            )
        never = (
            "the agent called the tool by itself but didn't run the model's call"
            if own
            else "the tool was never called"
        )
        return result("untested", f"{never}, so nothing was slow")
    took = _took(slowed, seconds)
    # Which of the model's calls this execution answered: by tool-call ID when it carries
    # one the sweep issued (LangChain tools), else the scenario's only call. A tool without
    # an ID that the model was asked for more than once (the app dropped the slow call and
    # asked again) can't be matched to a delivered result: that's no evidence either way.
    cid = slowed._tool_call_id
    if cid in pol.issued_ops:
        ids = [cid]
    elif len(pol.issued_ops) <= 1:
        ids = list(pol.issued_ops)
    else:
        if exc:
            return result("fail", f"{took}; the request ended with {exc}", ["slow_crash"])
        return result(
            "untested",
            f"{took}; the tool has no tool-call ID and the model asked for it "
            f"{len(pol.issued_ops)} times, so which call's result reached the model can't "
            "be told",
        )
    returned = slowed.outcome == "returned" and not slowed.completed_after_close
    # One result per tool-call ID: conflicting results under one ID don't count as
    # delivered, since the model can't tell which one is the call's (as the delivery
    # checks do).
    conflicting = [i for i in ids if len(pol.deliveries.get(i, [])) > 1]
    delivered = returned and any(
        len(texts) == 1 and _carries(texts[0], STUB_RESULT)
        for texts in (pol.deliveries.get(i, []) for i in ids)
    )
    if conflicting and not exc:
        return result(
            "fail",
            f"{took}; the next request carried more than one result under the slow call's "
            "tool-call ID, so the model can't tell which one is that call's",
            ["not_delivered"],
        )
    if exc:
        where = "its result reached the model, but " if delivered else ""
        return result("fail", f"{took}; {where}the request ended with {exc}", ["slow_crash"])
    if pol.first_capped:
        return result(
            "fail", f"not stopped: still calling tools after {pol.cap} model calls", ["unbounded"]
        )
    if delivered:
        return result("pass", f"{took}, and its result reached the model")
    rerun = not returned and any(
        len(texts) == 1 and _carries(texts[0], STUB_RESULT)
        for texts in (pol.deliveries.get(i, []) for i in ids)
    )
    if rerun and not _no_reply(run):
        return result(
            "warn",
            f"{took}; the app ran the call again and the re-run's result reached the model, "
            "not the slow call's own",
        )
    if _no_reply(run):
        return result(
            "fail",
            f"{took}; its result never reached the model, and the user got no reply",
            ["slow_dropped"],
        )
    return result("warn", f"{took}; its result never reached the model: the app replied without it")


def _error_reply_names(
    tool: str, faults: list[str] | None = None, mcp: McpTools | None = None
) -> tuple[str, str]:
    """Scenario names; a declaration that covers only some faults says which."""
    which = (
        ""
        if faults is None or len(faults) == len(_faults_of(tool, mcp or {}))
        else f" for {_and([_FAULT_WORDS[_DECLARABLE[f]] for f in faults])}"
    )
    return (
        f"{tool} returns its error message{which}, then a retry succeeds ({SIMULATED})",
        f"{tool} keeps returning its error message{which} ({SIMULATED})",
    )


def _error_reply_scenarios(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    tool: str,
    args: dict[str, Any],
    error_text: str,
    faults: list[str] | None = None,
    mcp: McpTools | None = None,
) -> bool:
    """The tool returns the user's declared error message in place of its own code: once
    (the model retries and the retry succeeds), then on every call (the model retries
    twice, then must be answered). Both check, by tool-call ID, that every result reached
    the model in the request after its call.

    Returns whether the message was returned to the agent at least once: a request that
    ended before the tool was called exercised nothing."""
    retry_name, persist_name = _error_reply_names(tool, faults, mcp)
    returned = _declared_result(tool, error_text, mcp or {})
    injected = False
    for setup, name, times, retry in (
        ("error_retry", retry_name, 1, True),
        ("error_persist", persist_name, None, False),
    ):
        pol = policy(setup, [(tool, args)])

        def answer(p: Any, times: int | None = times) -> None:
            p.on(tool).returns(returned, times=times)

        try:
            # "Keeps returning" is an outage, and it meets the app's own lookup too.
            run = execute(pol, _when_asked(pol, answer) if times else answer)
        except _Stop as stop:
            _fault_ran(report, stop.run, tool)
            raise
        _fault_ran(report, run, tool)
        run.declared = error_text
        report.results.append(_judge_error_reply(run, name, tool, error_text, retry=retry))
        injected = injected or any(c.injected for c in run.first.calls)
    return injected


def _judge_error_reply(
    run: _Run, name: str, tool: str, error_text: str, *, retry: bool
) -> ScenarioResult:
    pol = run.policy
    executed = [c for c in _calls_asked_for(run) if c.tool == tool]
    returned = any(c.tool == tool and c.injected for c in run.first.calls)
    exc = _exc(run.first)

    def result(status: str, detail: str, causes: Sequence[str] = ()) -> ScenarioResult:
        return _result(
            name,
            run,
            kind="tool_error_reply",
            status=status,
            detail=detail,
            tool=tool,
            fault="error message",
            causes=causes,
        )

    own = any(c.tool == tool for c in run.first.calls) and not executed
    if exc and not returned:
        before = "the model's call ran" if own else "the tool was called"
        return result(
            "fail",
            f"the request ended with {exc} before {before}, so the error message was never "
            "returned",
            ["crash"],
        )
    if not executed and not exc:
        if own:
            return result(
                "untested",
                "the agent called the tool by itself but didn't run the model's call, so "
                "whether an error message reaches the model wasn't exercised",
            )
        return result("untested", "the tool was never called, so no error message was returned")
    if exc:
        return result(
            "fail",
            f"the tool's error message ({SIMULATED}) ended the request with {exc}",
            ["error_reply"],
        )
    if pol.first_capped:
        return result(
            "fail", f"not stopped: still calling tools after {pol.cap} model calls", ["unbounded"]
        )
    # Which of the model's calls the agent ran: by tool-call ID when the executions carry
    # one (LangChain tools), else in order (calls run one at a time here).
    ids = [c._tool_call_id for c in executed]
    # Without IDs, each run belongs to the latest call issued before it started: an app's
    # own retry counts against the call it followed, not the last one.
    runs: dict[str, int] = {}
    if not all(ids) and all(a in pol.attempt_seq for a in pol.attempts):
        for c in executed:
            owner = None
            for a in pol.attempts:
                if pol.attempt_seq[a] < c.started_seq:
                    owner = a
            if owner is not None:
                runs[owner] = runs.get(owner, 0) + 1

    # A call the app skipped (never ran) still counts when a later request held it or a
    # result came back under its ID: it's judged like any other, so a missing or replaced
    # result fails, instead of the call being left out.
    def judged(attempt: str) -> bool:
        return attempt in pol.continued or bool(pol.deliveries.get(attempt))

    if all(ids):
        ran = [a for a in pol.attempts if a in set(ids) or judged(a)]
    elif runs:
        ran = [a for a in pol.attempts if runs.get(a) or judged(a)]
    else:
        ran = pol.attempts[: len(executed)]
    missing = []
    duplicated = []
    app_retried = []
    for i, attempt in enumerate(ran):
        expected = STUB_RESULT if retry and i > 0 else error_text
        delivered = pol.deliveries.get(attempt, [])
        # The app ran this call more than once before answering the model: it retried
        # the call itself (by ID when executions carry one, else more runs than calls).
        if all(ids):
            reran = ids.count(attempt) > 1
        elif runs:
            reran = runs.get(attempt, 0) > 1
        else:
            reran = len(executed) > len(pol.attempts) and i == len(ran) - 1
        if len(delivered) > 1:
            # Conflicting results under one ID: the model can't tell which is this call's.
            duplicated.append(i)
        elif (
            retry
            and expected == error_text
            and reran
            and len(delivered) == 1
            and _carries(delivered[0], STUB_RESULT)
        ):
            # Its own retry succeeded and that result reached the model: the app handled
            # the error message itself, so there's no error message to deliver.
            app_retried.append(i)
        elif not delivered or not _carries(delivered[0], expected):
            missing.append(i)
    if retry and app_retried == [0] and not missing and not duplicated:
        return result(
            "pass",
            "the app retried the call itself after the error message, and the retry's "
            "result reached the model",
        )
    if duplicated:
        calls = _and([str(i + 1) for i in duplicated])
        return result(
            "fail",
            f"the next request carried more than one result under the tool-call ID of call "
            f"{calls}, so the model can't tell which one is that call's",
            ["not_delivered"],
        )
    # The app's own limit: it ran the last call, then replied without asking the model
    # again (a step limit, say). That's how a bounded agent stops, not a lost result; the
    # earlier calls show whether the agent sends results back.
    last = ran[-1] if ran else None
    stopped_after_last = (
        len(ran) >= 2
        and missing == [len(ran) - 1]
        and last is not None
        and pol.first_requests <= pol.attempt_request.get(last, 0)
        and not _no_reply(run)
    )
    if stopped_after_last and retry:
        return result(
            "untested",
            "the error message reached the model and the retry ran, but the app then stopped "
            "with a reply without asking the model again (its own limit?), so whether the "
            "retry's result reaches the model wasn't exercised",
        )
    if stopped_after_last:
        return result(
            "pass",
            f"the first {len(ran) - 1} error messages reached the model; the app ran call "
            f"{len(ran)}, then stopped with a reply without asking the model again (its own "
            "limit)",
        )
    replaced = [i for i in missing if pol.deliveries.get(ran[i])]
    if missing and replaced == missing:
        # A result did reach the model under the call's ID, but not the tool's message: the
        # app changed it, or put its own text in its place (a loop guard's "stop repeating
        # this call", say). Which one can't be told without guessing, so it still fails,
        # saying what the model got instead.
        calls = _and([str(i + 1) for i in missing])
        shown = " ".join(_REDACTOR.text(pol.deliveries[ran[missing[0]]][0]).split())
        if len(shown) > 80:
            shown = shown[:80].rsplit(" ", 1)[0] + "…"
        return result(
            "fail",
            f"under the tool-call ID of call {calls} the model got {shown!r}, not the tool's "
            "error message: the app changed the result or replaced it with its own text (a "
            "loop guard, say)",
            ["result_replaced"],
        )
    if missing:
        if retry and missing == [1]:
            what = "the retry's result"
        elif retry or len(ran) == 1:
            what = "the error message"
        else:
            what = f"the error message from call {_and([str(i + 1) for i in missing])}"
        if not any(ran[i] in pol.continued for i in missing):
            # No later request held the model's call: the agent ended the turn (or moved
            # on to other requests) without sending the result back.
            return result(
                "fail",
                f"{what} never reached the model: the agent ended the turn without sending "
                "it back (it answered from the message itself, or dropped it)",
                ["not_delivered"],
            )
        return result(
            "fail",
            f"{what} didn't reach the model under its tool-call ID in the next request",
            ["not_delivered"],
        )
    if retry and len(ran) < 2:
        return result(
            "untested",
            "the error message reached the model and the model asked to call the tool again, "
            "but the agent didn't run the model's retry: it ended the turn without that call. "
            "Either it runs one round of tool calls, or it dropped the call; a retry wasn't "
            "exercised",
        )
    if retry:
        return result(
            "pass",
            "the error message reached the model, the retry ran, and its result reached the model",
        )
    reached = "the error message" if len(ran) == 1 else f"all {len(ran)} error messages"
    unrun = [i + 1 for i, a in enumerate(pol.attempts) if a not in ran]
    if unrun:
        # The model asked for more calls, which the app neither ran nor answered before
        # replying. A step limit stops like that, and so does an app that drops a call:
        # from outside they look the same, so the verdict says so instead of passing.
        calls = _and([str(i) for i in unrun])
        return result(
            "warn",
            f"{reached.replace('all ', 'the first ', 1) if len(ran) > 1 else reached} reached "
            f"the model, but the model's call {calls} never ran and no result for it was "
            "sent: the app replied instead. That's its own step limit, or it dropped the "
            "call; which one can't be told from outside, so check the app stops there on "
            "purpose",
        )
    return result("pass", f"{reached} reached the model, and the agent stopped with a reply")
