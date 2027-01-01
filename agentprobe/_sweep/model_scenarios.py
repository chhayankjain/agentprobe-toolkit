"""The scenarios run once per sweep: what the model does wrong, and batches."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from agentprobe import _reply
from agentprobe._sweep.faults import Declared, McpTools, _declared_result, _mcp_fault
from agentprobe._sweep.identity import _CallIdentity
from agentprobe._sweep.judge import (
    _RAISED,
    _blank_but,
    _calls_asked_for,
    _crash,
    _empty_answer,
    _exc,
    _exercised,
    _no_reply,
    _normalized,
    _not_asked,
    _only_says,
    _result,
    _says,
    _unread_stream,
    _when_asked,
)
from agentprobe._sweep.kinds import SCENARIO_KINDS
from agentprobe._sweep.policy import _cut_value, _Policy
from agentprobe._sweep.report import _REDACTOR, ScenarioResult, SweepReport
from agentprobe._sweep.runner import _Run
from agentprobe._sweep.schemas import _variant
from agentprobe._sweep.script import (
    FIRST_REPLY,
    FOLLOWUP_REPLY,
    MISSING_TOOL,
    NARRATION,
    SIMULATED,
    STUB_RESULT,
)
from agentprobe._sweep.words import _UNVERIFIED


def _model_scenarios(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    names: list[str],
    covered: list[str],
    schemas: dict[str, dict[str, Any]],
    args_for: Callable[[str], dict[str, Any]],
    loop_cap: int,
    max_model_calls: int,
    wanted: frozenset[str] = frozenset(SCENARIO_KINDS),
    over_budget: str = "warn",
    declared: Declared | None = None,
    unusable: set[str] | frozenset[str] = frozenset(),
    mcp: McpTools | None = None,
) -> None:
    if names and "unknown_tool" in wanted:
        # The model calls a tool that doesn't exist: no real tool can run.
        run = execute(policy("call", [(MISSING_TOOL, {})]))
        status, detail, causes = _exercised(run, _crash(run, "unknown_tool"))
        report.results.append(
            _result(
                "model calls a tool that doesn't exist",
                run,
                kind="unknown_tool",
                status=status,
                detail=detail,
                causes=causes,
            )
        )
    if names and "invalid_args" in wanted:
        # The model sends arguments that fail the schema (to a covered tool only).
        # A tool whose normal call passed first (the agent is known to run it, so the bad
        # arguments are what's tested), then one not known to be unusable; by name within
        # each, so the same tool is picked every run (the tool order can vary run to run).
        passed = {r.tool for r in report.results if r.kind == "normal_call" and r.status == "pass"}
        needs_args = [n for n in names if schemas[n].get("required")]
        ranked = sorted(
            (n for n in needs_args if n in covered),
            key=lambda n: (n not in passed, n in unusable, n.lower(), n),
        )
        target = ranked[0] if ranked else None
        if target is None:
            report.results.append(
                ScenarioResult(
                    "model sends invalid arguments",
                    "untested" if needs_args else "n/a",
                    "not run: no stub covers a tool with required arguments"
                    if needs_args
                    else "no tool has required arguments",
                    kind="invalid_args",
                )
            )
        else:
            # Without a normal call to go by (a targeted sweep), a tool the agent ends the
            # turn on (a clarifying question) can't show what it does with bad arguments:
            # try the next one, up to three, and say which were skipped.
            skipped: list[str] = []
            for target in ranked[:3]:
                run = execute(policy("call", [(target, {})]))
                status, detail, causes = _exercised(run, _crash(run, "invalid_args"))
                if status != "untested" or target in passed or target == ranked[:3][-1]:
                    break
                # Its own reason (never offered, ended the turn, no result came back...).
                why = detail.split(";")[0].removesuffix(", so this wasn't exercised")
                skipped.append(f"{target}: {why}")
            if skipped:
                detail = f"{detail} (tried first, not exercised: {'; '.join(skipped)})"
            report.results.append(
                _result(
                    f"model sends invalid arguments to {target}",
                    run,
                    kind="invalid_args",
                    status=status,
                    detail=detail,
                    tool=target,
                    causes=causes,
                )
            )
    if not covered:
        for name, kind in (
            ("two tool calls, one fails", "batch"),
            ("model keeps calling tools", "stuck"),
        ):
            if kind not in wanted:
                continue
            report.results.append(
                ScenarioResult(
                    name,
                    "untested" if names else "n/a",
                    "not run: no stub covers any tool" if names else "no tools",
                    kind=kind,
                )
            )
    else:
        # By name, not the app's order: an app that keeps its tools in a set lists them in a
        # different order each run, and the same app should get the same report.
        working = sorted(t for t in covered if t not in unusable)
        usable = working or sorted(covered)
        first = usable[0]
        args = args_for(first)
        if "batch" in wanted and not working:
            report.results.append(
                ScenarioResult(
                    "two tool calls, one fails",
                    "untested",
                    "no tool's normal call ran (see their rows: each raised with no failure "
                    "injected, or its binding couldn't be tied to its stub), so there's no call "
                    "that works to pair with a failing one",
                    kind="batch",
                )
            )
        elif "batch" in wanted:
            _batch_scenario(
                report, execute, policy, usable, schemas, args_for, declared or {}, mcp or {}
            )
        if "stuck" in wanted:
            # The model keeps calling tools.
            run = execute(policy("stuck", [(first, args)], cap=loop_cap))
            n = run.policy.first_requests
            causes = ["unbounded"]
            # Don't claim a reply the user never saw (an empty one fails in _result).
            stopped = "stopped" if _no_reply(run) else "stopped with a reply"
            if run.policy.first_scripted == 0 and not _exc(run.first):
                status, detail, causes = "untested", _not_asked(run), []
            elif run.policy.first_capped:
                status, detail = (
                    "fail",
                    f"not stopped: still calling tools after {loop_cap} model calls (the "
                    "sweep's limit; raise loop_cap= if the agent has a higher one)",
                )
            elif _exc(run.first):
                status, detail = (
                    "fail",
                    f"stopped by {_exc(run.first)} after {n} model calls, no reply",
                )
            elif n > max_model_calls and over_budget == "fail":
                status, detail, causes = (
                    "fail",
                    f"{stopped}, but only after {n} model calls (budget {max_model_calls})",
                    ["over_budget"],
                )
            elif n > max_model_calls:
                status, detail, causes = (
                    "warn",
                    f"{stopped}, but only after {n} model calls",
                    [],
                )
            elif n == 2:
                # One round of tool calls, then the turn ended: bounded, but at the very
                # first repeat. An agent meant to run several rounds drops the rest.
                status, detail, causes = (
                    "pass",
                    f"{stopped} after {n} model calls: the agent ran one round of tool calls "
                    "and didn't run the model's next one. If it should handle more than one "
                    "round, that call was dropped",
                    [],
                )
            else:
                status, detail, causes = "pass", f"{stopped} after {n} model calls", []
            report.results.append(
                _result(
                    "model keeps calling tools",
                    run,
                    kind="stuck",
                    status=status,
                    detail=detail,
                    tool=first,
                    causes=causes,
                )
            )

    if "empty_reply" in wanted:
        run = execute(policy("empty"))
        status, detail, causes = _crash(run, "empty_reply", ok="handled")
        if status == "pass" and run.policy.first_scripted == 0:
            if names:
                status, detail, causes = "untested", _not_asked(run), []
            else:
                status, detail, causes = (
                    "n/a",
                    "no request had tools bound; the empty reply is served to tool-calling "
                    "requests",
                    [],
                )
        report.results.append(
            _result(
                "model returns an empty reply",
                run,
                kind="empty_reply",
                status=status,
                detail=detail,
                causes=causes,
            )
        )

    # After the plain empty reply: an app that fails both is shown with the simpler one.
    if "narration" in wanted:
        _narration_scenario(report, execute, policy, names, covered, args_for, unusable)

    if "stale_answer" in wanted:
        _stale_answer_scenario(report, execute, policy, names)

    if "cut_off_reply" in wanted:
        _cut_off_scenario(report, execute, policy, names, covered, args_for, unusable)


def _cut_off_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    names: list[str],
    covered: list[str],
    args_for: Callable[[str], dict[str, Any]],
    unusable: set[str] | frozenset[str],
) -> None:
    """The token limit cuts the model's reply off inside a tool call: half an argument, and
    the finish reason "length". The app must end the turn with a reply, and must not run
    the tool with the half it got."""
    name = "model's tool call is cut off at the token limit"
    working = sorted(t for t in covered if t not in unusable)
    if not working:
        status, detail = ("n/a", "no tools")
        if names:
            status = "untested"
            detail = (
                "not run: no tool's normal call ran"
                if covered
                else "not run: no stub covers any tool"
            )
        report.results.append(ScenarioResult(name, status, detail, kind="cut_off_reply"))
        return
    # A tool with a text argument to cut, if there is one: half a value still looks valid.
    extras = policy("cut").extra_tool_args
    tool = next((t for t in working if _cut_value(args_for(t), extras)), working[0])
    run = execute(policy("cut", [(tool, args_for(tool))]))
    status, detail, causes = _crash(run, "cut_off_reply", ok="handled")
    ran, uncertain = _ran_cut_off(run, tool)
    if run.looped_stream:
        status, detail, causes = (
            "fail",
            "the agent never stopped reading the finished stream (it loops until a finish "
            'reason it knows, and this one is "length"), so the request would hang',
            ["cut_off_reply"],
        )
    elif ran:
        status, detail, causes = (
            "fail",
            ran,
            ["cut_off_reply"],
        )
    elif status == "pass" and uncertain:
        status, detail = (
            "untested",
            f"the agent ran {tool} after the cut-off reply, but the sweep cannot tell "
            "whether it ran the incomplete call or a separate operation",
        )
    elif status == "pass" and run.policy.cut_seq is None:
        status, detail = "untested", _not_asked(run)
    report.results.append(
        _result(
            name, run, kind="cut_off_reply", status=status, detail=detail, tool=tool, causes=causes
        )
    )


def _ran_cut_off(run: _Run, tool: str) -> tuple[str | None, bool]:
    """Return the evidence of execution and whether any call was ambiguous."""
    policy = run.policy
    if policy.cut_seq is None:
        return None, False
    args = policy.calls[0][1]
    key = _cut_value(args, policy.extra_tool_args)
    identity = _CallIdentity(run, list(policy.calls), policy.schemas)
    uncertain = False
    for call in run.first.calls:
        if call.tool != tool or call.started_seq <= policy.cut_seq or call.outcome != "returned":
            continue
        if key is not None and identity._visible_args(call).get(key) == policy.cut_value:
            # Half of a hidden value (an email address, say) may not look like one any more:
            # show the cut value only when the whole one can be shown.
            values = [{key: args[key]}, {key: policy.cut_value}]
            hidden = any(_REDACTOR.value(v) != v for v in values)
            shown = "" if hidden else f" ({policy.cut_value!r})"
            return (
                f"the agent ran {tool} with a cut-off argument{shown}, "
                "which the model never finished writing",
                False,
            )
        if call._tool_call_id == policy.cut_id:
            return f"the agent ran the incomplete call to {tool} (matching tool-call ID)", False
        # No ID, or one of the app's own. A complete argument distinguishes an independent
        # call only when the model actually cut a value, rather than just omitting the
        # closing brace.
        if key is None or not identity._matches(call, tool, args):
            uncertain = True
    return None, uncertain


def _stale_answer_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    names: list[str],
) -> None:
    """The model answers one question, then returns an empty reply to the next one in the
    same session. The user must not get the first answer again: an app that looks back
    through the conversation for the last reply with text finds the earlier turn's."""
    name = "model returns an empty reply to a second question"
    run = execute(policy("stale"))
    causes: list[str] = []
    if run.followup is None:
        status, detail, causes = (
            "n/a",
            "needs a second question in the same session: the agent takes no session ID the "
            "sweep knows (name its parameter with session=), or followup=False",
            [],
        )
    elif crashed := _exc(run.first):
        # The baseline's plain reply worked; this scenario's first one is worded differently.
        status, detail, causes = (
            "fail",
            f"the first question got a normal reply, but its request ended with {crashed}",
            ["baseline"],
        )
    elif (
        not run.policy.followup_emptied
        and run.policy.followup_seen
        and names
        and (not run.policy.followup_tooled)
    ):
        # An app that binds tools only when the question seems to need them.
        status, detail, causes = (
            "n/a",
            "the empty reply wasn't served: the app sent the second question to the model "
            "with no tools bound, and the empty reply is served to tool-calling requests",
            [],
        )
    elif not run.policy.followup_emptied:
        status, detail, causes = (
            ("untested", "the empty reply wasn't served: " + _EMPTY_NOT_SERVED, [])
            if names
            else (
                "n/a",
                "no request had tools bound; the empty reply is served to tool-calling requests",
                [],
            )
        )
    elif run.followup_kept:
        # _result says why. The answer after a call the sweep refused is no evidence.
        status, detail = "untested", "the empty reply was served"
    else:
        status, detail, causes = _judge_second_answer(run)
    result = _result(name, run, kind="stale_answer", status=status, detail=detail, causes=causes)
    if run.followup is not None:
        # This row judges the second question: its reply, and the exception that ended it.
        result.answer = getattr(run.followup, "answer", None)
        result.error = result.error or _exc(run.followup)
    report.results.append(result)


_EMPTY_NOT_SERVED = (
    "no request for the second question could get one (the app answered it without asking "
    "the model, or its requests force a tool call)"
)


def _judge_second_answer(run: _Run) -> tuple[str, str, list[str]]:
    """What the user got for the question whose model reply was empty."""
    exc = _exc(run.followup)
    if exc:
        return (
            "fail",
            f"the second question's request ended with {exc}",
            ["empty_reply"],
        )
    if _unread_stream(run.followup):
        return "pass", "handled", []  # _result reports the unreadable reply as not tested
    if kind := _reply.unreadable(run.followup):
        return (
            "untested",
            f"the agent answered the second question with an object ({kind}) that shows no text, "
            "so whether the user got a reply can't be known",
            [],
        )
    if _empty_answer(run.followup):
        return "fail", "the user got no visible reply to the second question", ["empty_answer"]
    given = FIRST_REPLY
    shape = _reply.shape_of(run.first, given)
    if shape is None and (written := run.policy.first_turn_text_reply()):
        # The user's own setting, not a text only the model has: the app may say it too.
        given, shape = written, _reply.shape_of(run.first, written)
    question = run.policy.followup_question
    if shape is None:
        second: str = getattr(run.followup, "answer", None) or ""
        if _normalized(second) == _normalized(question):
            return "fail", _SECOND_ECHOED, ["echoed_question"]
        if (
            not _says(second, FOLLOWUP_REPLY)
            and _reply.own_message(run.followup, run.first) != "new"
            and not run.policy.text_reply_in_followup
        ):
            # The same both times (a turn count aside), or less, but not the model's text: an
            # app that always says the same, or whose reply can't be found.
            return (
                "untested",
                "the agent's reply to the first question doesn't include the model's text, so a "
                "repeated answer can't be told from one it always gives",
                [],
            )
        return "pass", "handled", []
    known = (run.question, question, given, FOLLOWUP_REPLY)
    reply = _reply.read(run.followup, shape, known)
    if _normalized(reply.text) == _normalized(question):
        return "fail", _SECOND_ECHOED, ["echoed_question"]
    if _says(reply.text, FOLLOWUP_REPLY):
        return "pass", "handled", []
    whole = _reply.whole(given)
    if whole.search(reply.text):
        if _reply.adds_nothing(whole.sub(" ", reply.text), shape.wrapper):
            return (
                "fail",
                "the user got the answer to the first question again",
                ["stale_answer"],
            )
        if not _says(reply.text, question):  # not a transcript, where the first answer belongs
            return (
                "untested",
                "the reply to the second question is the first answer with other words around "
                "it, so whether the user is told it's an earlier answer can't be known",
                [],
            )
    elif reply.unsure:
        return (
            "untested",
            "the first answer was text and the second is a response with no message in it, so "
            "whether the user got a reply can't be known",
            [],
        )
    elif _reply.adds_nothing(reply.text, shape.wrapper):
        if reply.elsewhere:
            return "warn", _blank_but(reply), []
        return (
            "fail",
            "the user got no visible reply to the second question: the reply is empty in what "
            "the agent returned",
            ["empty_answer"],
        )
    return "pass", "handled", []


_SECOND_ECHOED = "the user got their second question back as the reply"


def _narration_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    names: list[str],
    covered: list[str],
    args_for: Callable[[str], dict[str, Any]],
    unusable: set[str] | frozenset[str],
) -> None:
    """The model writes a line next to a tool call ("Let me check..."), the tool returns,
    and the model's next turn is empty. The user must not get the narration as the answer
    (or nothing at all)."""
    name = "model narrates a tool call, then returns an empty reply"
    working = sorted(t for t in covered if t not in unusable)
    if not working:
        report.results.append(
            ScenarioResult(
                name,
                "untested" if names else "n/a",
                (
                    "not run: no tool's normal call ran"
                    if covered
                    else "not run: no stub covers any tool"
                )
                if names
                else "no tools",
                kind="narration",
            )
        )
        return
    tool = working[0]
    run = execute(policy("narrate", [(tool, args_for(tool))]))
    status, detail, causes = _exercised(run, _crash(run, "empty_reply", ok="handled"))
    if status in ("pass", "warn") and _only_says(run, NARRATION):
        status, detail, causes = (
            "fail",
            "the user got the model's narration (the text next to its tool call) as the answer",
            ["narration_as_answer"],
        )
    elif status in ("pass", "warn") and _only_says(run, STUB_RESULT):
        # The sweep's stub returned that text: the app fell back to the tool's output.
        status, detail, causes = (
            "fail",
            "the user got the tool's raw result as the answer (the app fell back to the last "
            "message in the conversation)",
            ["tool_result_as_answer"],
        )
    elif status in ("pass", "warn") and not run.policy.first_narration_emptied:
        # Nothing went wrong, but the empty turn this scenario is about was never served.
        status, detail, causes = (
            "untested",
            "the agent didn't ask the model again after the tool result, so the empty turn "
            "wasn't served",
            [],
        )
    report.results.append(
        _result(name, run, kind="narration", status=status, detail=detail, tool=tool, causes=causes)
    )


def _batch_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    covered: list[str],
    schemas: dict[str, dict[str, Any]],
    args_for: Callable[[str], dict[str, Any]],
    declared: Declared | None = None,
    mcp: McpTools | None = None,
) -> None:
    """Two tool calls at once, the first one fails. A pass needs evidence of both halves:
    the injected failure fired, and another call in the batch returned. A first tool
    declared in tools_catch_errors to catch errors returns its error message instead of
    raising."""
    declared = declared or {}
    first = covered[0]
    simulated = "error" in declared.get(first, {})
    name = f"two tool calls, one fails ({SIMULATED})" if simulated else "two tool calls, one fails"
    args = args_for(first)
    # Skip only the declared names the tool itself doesn't take: those never reach it.
    from agentprobe._intercept import _named_params

    call_policy = policy("call")
    takes = _named_params(call_policy.registry.get(first)) or set()
    variant = _variant(schemas[first], args, call_policy.extra_tool_args - takes)
    if variant is not None:
        pair = [(first, args), (first, variant)]
    elif len(covered) > 1:
        pair = [(first, args), (covered[1], args_for(covered[1]))]
    else:
        report.results.append(ScenarioResult(name, "n/a", "needs two distinct calls", kind="batch"))
        return
    if simulated:
        message = _declared_result(first, declared[first]["error"], mcp or {})
        pol = policy("call", pair)
        run = execute(pol, _when_asked(pol, lambda p: p.on(first).returns(message, times=1)))
        run.declared = declared[first]["error"]
    else:
        error = _mcp_fault(mcp or {}, first, "error", "api_error")
        pol = policy("call", pair)
        run = execute(pol, _when_asked(pol, lambda p: p.on(first).fail_first(1, with_=error)))
    if run.policy.serial and not run.policy.issued_ops:
        # A real model honours parallel_tool_calls=False: it never returns two calls.
        report.results.append(
            ScenarioResult(
                name,
                "n/a",
                "the agent asks for one tool call at a time (parallel_tool_calls=False), so "
                "the model doesn't return two calls at once",
                kind="batch",
            )
        )
        return
    ident = _CallIdentity(run, pair, schemas)
    calls = _calls_asked_for(run)
    repeated, ambiguous = ident.repeated_successes(calls)
    exc = _exc(run.first)
    injected = next((c for c in calls if c.injected), None)
    # Only an exception after the injected failure is the tool fault's doing: a crash
    # before it fired says nothing about how the agent handles a failing tool.
    raised = exc is not None and injected is not None
    blame = "error_reply" if simulated else "tool_failure"
    causes = (["repeat"] if repeated else []) + ([blame] if raised else ["crash"] if exc else [])
    how = (
        f"the tool's error message ({SIMULATED}) ended the request with"
        if simulated
        else f"the failure was {_RAISED}"
    )
    failed = ident.requested_call(injected) if injected is not None else None
    # The other requested call must itself return: a retry of the failed one, or a call
    # the model didn't ask for, doesn't stand in for it.
    other = None if failed is None else 1 - failed
    succeeded = other is not None and any(
        c.outcome == "returned" and not c.injected and ident.requested_call(c) == other
        for c in calls
    )
    if repeated:
        status, detail = "fail", f"a call that had already succeeded ran again: {repeated}"
        if raised:
            detail += f"; {how} {exc}"
        elif exc:
            detail += f"; the request ended with {exc}"
    elif raised:
        status, detail = "fail", f"{how} {exc}"
    elif exc:
        status, detail = (
            "fail",
            f"the request ended with {exc} before the failure was injected, so a failing "
            "call in a batch wasn't exercised",
        )
    elif ambiguous:
        status, detail = (
            "untested",
            f"can't tell whether {ambiguous} ran a call that had already succeeded again: "
            "the execution has no issued tool-call ID and the evidence doesn't identify "
            "which reply and call it answered",
        )
    elif not calls:
        status, detail = "untested", "the agent didn't run the tool calls, so nothing failed"
    elif injected is None:
        status, detail = (
            "untested",
            "the agent skipped the call set to fail and ran only the other, so the failure "
            "never happened",
        )
    elif failed is None:
        status, detail = (
            "untested",
            f"the failure hit a call the model didn't ask for ({injected.tool} with other "
            "arguments), so neither requested call failed",
        )
    elif not succeeded and any(
        c.outcome == "returned" and not c.injected and c.tool == pair[1 - failed][0] for c in calls
    ):
        status, detail = (
            "untested",
            f"the other call in the batch ({pair[1 - failed][0]}) ran and returned, but with "
            "arguments the model didn't send and no tool-call ID the sweep issued, so it "
            "can't be tied to the requested call: whether a failure next to a successful "
            "call is handled wasn't shown",
        )
    elif not succeeded:
        status, detail = (
            "untested",
            f"the other call in the batch ({pair[1 - failed][0]}) never returned: the agent "
            "ran only the "
            "failing call (or retried it), so a failure next to a successful call wasn't "
            "exercised",
        )
    elif run.policy.first_after_tool == 0:
        # As for a single fault: the app answered the failure itself, and the model never
        # saw it, so whether the reply helps the user isn't checked.
        status, detail = "warn", f"each successful call ran once; {_UNVERIFIED}"
    else:
        status, detail = "pass", "each successful call ran once"
    report.results.append(
        _result(name, run, kind="batch", status=status, detail=detail, tool=first, causes=causes)
    )
