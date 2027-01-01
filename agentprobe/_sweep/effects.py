"""The side-effect scenario: an action whose reply was lost must not run twice."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentprobe._sweep.faults import McpTools, _declared_result, _mcp_fault
from agentprobe._sweep.identity import _call_args, _CallIdentity
from agentprobe._sweep.judge import _calls_asked_for, _crash, _result, _when_asked
from agentprobe._sweep.policy import _Policy
from agentprobe._sweep.report import SweepReport
from agentprobe._sweep.runner import _Run
from agentprobe._sweep.script import SIMULATED
from agentprobe._sweep.words import _and

_LOST_REPLY = "goes through, but the app sees a timeout"


@dataclass
class _Effects:
    """What a run did with one action (see :func:`_effects`)."""

    attempts: int = 0
    count: int = 0
    #: Every attempt carried the idempotency key.
    keyed: bool = False
    #: Effects the app didn't call another tool right before, the first one included.
    unchecked: int = 0
    #: The tools it called right before the others.
    consulted: list[str] = field(default_factory=list)
    #: Calls for the same request (by its ID) with other arguments.
    changed: int = 0
    #: Attempts look like they share a key, but its value can't be read (a class of the app's).
    unread: bool = False
    #: The same of their other arguments: the attempts may be different actions.
    unread_args: bool = False


def _effects(run: _Run, tool: str, args: dict[str, Any], key: str | None) -> _Effects:
    """How often *run* attempted the scenario's action, and how many effects that has. An
    attempt is a call that returned, or the one whose reply the sweep lost; a call that raised
    by itself did nothing. Without a key each attempt is an effect. With one, attempts that
    share its value are one."""
    from agentprobe._probe.values import _exact_or_opaque, _has_opaque

    schema = run.policy.schemas.get(tool) or {}
    identity = _CallIdentity(run, [(tool, args)], {tool: schema})
    # In the form calls are recorded in, so a default left out equals the same one sent.
    defaults = {k: _exact_or_opaque(v) for k, v in identity.defaults[tool].items()}

    def operation(call: Any) -> str:
        shown = {**defaults, **identity._visible_args(call)}
        shown.pop(key or "", None)
        return json.dumps(shown, sort_keys=True, default=repr)

    def attempted(calls: Sequence[Any]) -> list[Any]:
        return [c for c in calls if c.tool == tool and (c.injected or c.outcome == "returned")]

    # A call the app makes before it first asks the model isn't the action, and neither is
    # one in the follow-up when the first turn never ran the action.
    asked = _calls_asked_for(run)
    if not attempted(asked):
        return _Effects()
    calls = [*asked, *(run.followup.calls if run.followup is not None else ())]
    ours = attempted(calls)
    first = ours[0]
    # The same action has the same arguments: a refund of another order is another action.
    same = [c for c in ours if operation(c) == operation(first)]
    out = _Effects(len(same))
    out.unread_args = any(
        _has_opaque(v) for c in same for k, v in identity._visible_args(c).items() if k != key
    )
    out.changed = sum(
        1
        for c in ours
        if c._tool_call_id
        and c._tool_call_id == first._tool_call_id
        and operation(c) != operation(first)
    )
    default = defaults.get(key or "")  # what an attempt that leaves it out sends
    keys = [_call_args(c, identity.names).get(key, default) if key else None for c in same]
    out.keyed = all(k not in (None, "") for k in keys)
    seen: set[str] = set()
    consulted: set[str] = set()
    for n, (call, value) in enumerate(zip(same, keys, strict=True)):
        if value not in (None, ""):  # without a key it can't be matched: an effect of its own
            shown = json.dumps(value, sort_keys=True, default=repr)
            if shown in seen:
                out.unread |= "<opaque " in shown
                continue
            seen.add(shown)
        out.count += 1
        since = same[n - 1].started_seq if n else call.started_seq
        before = {c.tool for c in calls if since < c.started_seq < call.started_seq} - {tool}
        consulted |= before
        out.unchecked += not before
    out.consulted = sorted(consulted)
    return out


def _side_effect_scenario(
    report: SweepReport,
    execute: Callable[..., _Run],
    policy: Callable[..., _Policy],
    tool: str,
    args: dict[str, Any],
    key: str | None,
    base: _Run,
    declared: Mapping[str, str],
    mcp: McpTools,
) -> None:
    """The action goes through and its reply is lost: the app must not run it again. *base*,
    the same request with nothing lost, says how often the app runs it anyway."""
    name = f"{tool} {_LOST_REPLY}"
    message = declared.get("timeout")

    def lose_the_reply(p: Any) -> None:
        if message is not None:  # the tool catches its timeout and returns this instead
            p.on(tool).returns(_declared_result(tool, message, mcp), times=1)
        else:
            p.on(tool).fail_first(1, with_=_mcp_fault(mcp, tool, "timeout", "timeout"))

    pol = policy("call", [(tool, args)])
    run = execute(pol, _when_asked(pol, lose_the_reply))
    did = _effects(run, tool, args, key)
    normal = _effects(base, tool, args, key)
    usual = max(normal.count, 1)
    causes: list[str] = []
    if did.attempts == 0:
        status, detail = "untested", "the tool was never called, so no reply was lost"
    else:
        status, detail, causes = _crash(run, "tool_failure")
        if did.count > usual >= did.unchecked:
            # Trying again is right if that tool said the action never happened. The sweep's
            # stub gave it a placeholder, so what the app made of the answer proves nothing.
            unsure = (
                f"the app called {_and(did.consulted)} and then ran {tool} again. If it was "
                "checking whether the first attempt went through, a repeat can be right, and the "
                "sweep's placeholder answer can't show it. Test both answers with probe() and "
                "returns()"
            )
            if status == "pass":
                status, detail = "untested", unsure
            else:
                detail = f"{detail}; {unsure}"
        elif did.count > usual and did.unread_args:
            unsure = (
                f"the app ran {tool} {did.attempts} times, and the sweep can't read all its "
                "arguments (a class of the app's own), so it can't tell whether that repeats the "
                "action or is another one"
            )
            if status == "pass":
                status, detail = "untested", unsure
            else:
                detail = f"{detail}; {unsure}"
        elif did.count > usual:
            how = (
                ""
                if key is None
                else f", each with another {key}"
                if did.keyed
                else f", without a {key} on every attempt"
            )
            repeated = (
                f"the app ran it {did.attempts} times{how} for one request, though the first "
                f"may have gone through: {did.count} effects instead of {usual}"
            )
            detail = repeated if status == "pass" else f"{repeated}; {detail}"
            status, causes = "fail", ["duplicate_effect", *causes]
        elif status == "pass" and did.changed > normal.changed:
            status, detail = (
                "untested",
                f"the app ran {tool} again for the same request with other arguments, and the "
                "sweep can't tell whether that repeats the action or is another one",
            )
        elif status == "pass" and did.unread:
            status, detail = (
                "untested",
                f"the app ran {tool} {did.attempts} times, and the sweep can't read its {key} (a "
                "class of the app's own), so it can't tell whether the attempts share one",
            )
        elif status == "pass":
            if key is None or did.attempts == did.count:
                detail = "not repeated"
            elif did.count == 1:
                detail = (
                    f"attempted {did.attempts} times with the same {key}: one effect, if the "
                    "service ignores a repeated key"
                )
            else:
                detail = (
                    f"attempted {did.attempts} times: {did.count} effects, no more than without a "
                    f"lost reply, if the service ignores a repeated {key}"
                )
    if message is not None:
        detail = f"{detail} ({SIMULATED})"
    report.results.append(
        _result(
            name,
            run,
            kind="side_effect_timeout",
            status=status,
            detail=detail,
            tool=tool,
            fault=_LOST_REPLY,
            causes=causes,
        )
    )
