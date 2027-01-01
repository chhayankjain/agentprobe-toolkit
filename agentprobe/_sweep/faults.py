"""Which faults each tool gets: declared error replies and MCP failures."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from agentprobe._mcp import McpFaults, mcp_faults, mcp_result
from agentprobe._sweep.kinds import _RAISING_KINDS, SCENARIO_KINDS
from agentprobe._sweep.report import ScenarioResult, SweepReport
from agentprobe._sweep.words import _and
from agentprobe.errors import ProbeError

#: Tool faults a declaration can name, and how each reads in a scenario name.
_FAULTS = {"error": "raises an error", "timeout": "times out", "rate_limit": "is rate limited"}

_FAULT_KEYS = {label: key for key, label in _FAULTS.items()}

#: Only tools that call an MCP server have a connection to lose.
_DISCONNECT = "loses its server connection"

#: The faults tools_catch_errors can name.
_DECLARABLE = {**_FAULTS, "disconnect": _DISCONNECT}

#: The MCP tools among the agent's, each with what it raises, or None if the installed
#: versions couldn't be asked.
McpTools = Mapping[str, McpFaults | None]


def _elsewhere_detail(place: str) -> str:
    return (
        f"not run: the app also holds this tool's function in {place}, where a call would run "
        "its real code. Name every lookup the app uses in tools_from=, or remove this one"
    )


def _faults_of(tool: str, mcp: McpTools) -> dict[str, str]:
    """The faults *tool* can have, by the key tools_catch_errors uses."""
    return _DECLARABLE if tool in mcp else _FAULTS


def _declared_result(tool: str, message: str, mcp: McpTools) -> Any:
    """A declared error message, in the shape *tool*'s results have."""
    return mcp_result(message) if tool in mcp else message


#: What a tool returns instead of raising, per fault: {tool: {"error": message, ...}}.
Declared = dict[str, dict[str, str]]


def _mcp_faults(report: SweepReport, tools: Sequence[str]) -> McpTools:
    """What each MCP tool raises when it fails, and a note on how those failures arrive."""
    out = {tool: mcp_faults(tool) for tool in tools}
    known = [t for t, faults in out.items() if faults is not None]
    if known:
        report.notes.append(
            f"MCP tools: {_and(known)}. An error or a rate limit is raised the way "
            "langchain-mcp-adapters reports the server's error result (from 0.3 it goes to the "
            "model by default); a timeout or a lost connection is raised as the MCP client's "
            "McpError. The adapter's tool_interceptors don't run."
        )
    missing = [t for t in tools if t not in known]
    if missing:
        report.notes.append(
            f"{_and(missing)}: MCP tools, but the installed mcp and langchain-mcp-adapters "
            "versions didn't give the exceptions they raise, so the sweep raised its own. An "
            "error the adapter sends to the model can be reported here as ending the request, "
            "and a lost connection wasn't tested."
        )
    return out


def _mcp_fault(mcp: McpTools, tool: str, fault: str, default: str) -> Any:
    """What *tool* raises for *fault*: an MCP tool's own exception, else *default*."""
    faults = mcp.get(tool)
    return default if faults is None else getattr(faults, fault)


def _beyond_hint(unknown: Sequence[str], schemas: Mapping[str, Any], max_tools: int) -> str:
    """For names the agent does have, beyond the tools the sweep picked: how to add them."""
    beyond = [n for n in unknown if n in schemas]
    if not beyond:
        return ""
    return (
        f" ({_and(sorted(beyond))} {'is' if len(beyond) == 1 else 'are'} among the agent's "
        f"tools, past the first max_tools={max_tools}: raise max_tools= or name it in tools=)"
    )


def _declared_errors(value: Mapping[str, str | Mapping[str, str]] | None) -> Declared:
    """Normalise tools_catch_errors: a message covers every fault; a mapping names the
    faults the tool catches, and the ones it doesn't name still raise."""
    if value is None:
        return {}
    example = (
        'e.g. tools_catch_errors={"search": "(search failed: 503)"}, or per fault '
        '{"search": {"error": "(search failed: 503)"}}'
    )
    if not isinstance(value, Mapping):
        raise ProbeError(
            f"tools_catch_errors maps each tool name to the error message it returns, {example}"
        )
    out: Declared = {}
    for name, given in value.items():
        if not isinstance(name, str):
            raise ProbeError(f"tools_catch_errors keys are tool names, {example}")
        per = dict.fromkeys(_DECLARABLE, given) if isinstance(given, str) else given
        if not isinstance(per, Mapping) or not per:
            raise ProbeError(f"tools_catch_errors needs an error message for {name!r}, {example}")
        unknown = [k for k in per if k not in _DECLARABLE]
        if unknown:
            raise ProbeError(
                f"tools_catch_errors[{name!r}] names {_and([repr(k) for k in unknown])}; "
                f"the faults are {_and([repr(k) for k in _DECLARABLE])}. The message each fault "
                "returns must be a string; a tool that returns its error as a dict or object "
                "isn't supported yet: give the text the model receives"
            )
        for message in per.values():
            if not isinstance(message, str) or not message.strip():
                raise ProbeError(
                    f"tools_catch_errors needs a non-empty error message for {name!r}, {example}"
                )
        out[name] = {k: per[k] for k in _DECLARABLE if k in per}
    return out


def _message_groups(faults: Mapping[str, str]) -> list[tuple[list[str], str]]:
    """The declared messages, each with the faults that return it, in fault order."""
    groups: dict[str, list[str]] = {}
    for fault, message in faults.items():
        groups.setdefault(message, []).append(fault)
    return [(keys, message) for message, keys in groups.items()]


def _require_requested(
    report: SweepReport,
    wanted: frozenset[str],
    declared: Declared,
    replaced: set[tuple[str, str]],
    acting: Mapping[str, str | None],
) -> None:
    """A targeted sweep must not pass on a requested scenario that never ran.

    A raise scenario for a fault the tool is declared to catch stays n/a when the declared
    message for that same fault was returned to the agent instead: the request was met
    another way. If it never was (its scenarios didn't run, or the request ended before
    the tool was called), nothing tested that fault, so it's a gap."""
    for r in report.results:
        if r.kind not in wanted or r.status != "n/a":
            continue
        if r.kind == "tool_fault" and (r.tool, _FAULT_KEYS.get(r.fault or "")) in replaced:
            continue
        if r.kind == "tool_disconnect" and (r.tool, "disconnect") in replaced:
            continue
        r.status = "untested"
        r.detail = f"requested, but it doesn't apply here: {r.detail}"
        if r.kind in _RAISING_KINDS and r.tool in declared and "tool_error_reply" not in wanted:
            r.detail += '; add "tool_error_reply" to include to test the declared message'
    ran = {r.kind for r in report.results}
    for kind in SCENARIO_KINDS:
        if kind in wanted and kind not in ran:
            why = (
                "requested, but no tool is declared in tools_catch_errors"
                if kind == "tool_error_reply" and not declared
                else "requested, but no tool is named in side_effects"
                if kind == "side_effect_timeout" and not acting
                else "requested, but the sweep found no MCP tool (made by langchain-mcp-adapters)"
                if kind == "tool_disconnect"
                else "requested, but it didn't run (no tool to run it on, or the sweep stopped)"
            )
            report.results.append(
                ScenarioResult(f"requested scenario: {kind}", "untested", why, kind=kind)
            )
    report.notes.append(
        "targeted sweep: only "
        + _and([k for k in SCENARIO_KINDS if k in wanted])
        + " requested; other scenarios didn't run."
    )
