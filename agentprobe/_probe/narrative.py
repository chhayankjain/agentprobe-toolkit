"""The words ``ProbeResult.narrative()`` uses."""

from __future__ import annotations

from collections.abc import Sequence

from agentprobe._probe.records import CallRecord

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
    if kind == "change":
        return "returned its result with one change", "injected"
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
