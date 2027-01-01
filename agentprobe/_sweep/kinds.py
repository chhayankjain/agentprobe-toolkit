"""The sweep's scenario kinds, and the release each newer one first ran in."""

from __future__ import annotations

#: Scenario kinds a sweep can run, for ``sweep(..., include=[...])``. The plain-reply
#: baseline always runs: every scenario is measured against it.
SCENARIO_KINDS: tuple[str, ...] = (
    "normal_call",
    "tool_fault",
    "tool_disconnect",
    "tool_empty",
    "unknown_tool",
    "invalid_args",
    "batch",
    "stuck",
    "empty_reply",
    "narration",
    "stale_answer",
    "cut_off_reply",
    "tool_error_reply",
    "tool_slow",
    "side_effect_timeout",
    "stopped_request",
    "model_failure",
)

#: The release each scenario kind first ran in, for kinds added since 1.11.0 (the first
#: release that saved reports): comparing with a report an older release saved, a failure
#: of a kind it never ran isn't counted as newly failing. Every new kind goes here.
_KIND_ADDED_IN: dict[str, str] = {
    "narration": "1.12.0",
    "tool_disconnect": "1.12.0",
    "stale_answer": "1.12.0",
    "cut_off_reply": "1.12.0",
    "side_effect_timeout": "1.13.0",
    "stopped_request": "1.13.0",
    "model_failure": "1.13.0",
}

#: The release that added a check every scenario runs, by its cause: a report an earlier
#: release saved couldn't have failed on it.
_CAUSE_ADDED_IN = {"unpaired_tool_call": "1.12.0"}

#: Kinds run on every tool, so each tool needs a stub.
_PER_TOOL_KINDS = frozenset(
    {
        "normal_call",
        "tool_fault",
        "tool_disconnect",
        "tool_empty",
        "tool_error_reply",
        "tool_slow",
        "side_effect_timeout",
    }
)

#: Kinds where a tool raises.
_RAISING_KINDS = ("tool_fault", "tool_disconnect")

_FAULT_WORDS = {
    "raises an error": "errors",
    "times out": "timeouts",
    "is rate limited": "rate limits",
    "loses its server connection": "lost connections",
}

_PASS_LABELS = {
    "baseline": "plain reply",
    "normal_call": "normal tool calls",
    "tool_empty": "empty tool results",
    "unknown_tool": "unknown tool name",
    "invalid_args": "invalid arguments",
    "batch": "two-call batch",
    "stuck": "stuck model stopped",
    "empty_reply": "empty model reply",
    "narration": "narration, then an empty reply",
    "stale_answer": "no earlier answer repeated",
    "cut_off_reply": "cut-off tool call",
    "tool_error_reply": "error messages (simulated, declared)",
    "tool_slow": "slow tool waited for",
    "side_effect_timeout": "action not repeated after a lost reply",
    "stopped_request": "next question after a stopped request",
    "model_failure": "rate-limited model",
}
