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

import asyncio
import concurrent.futures
import contextlib
import contextvars
import copy
import functools
import importlib
import inspect
import json
import math
import os
import pathlib
import re
import sys
import time
import types
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, NoReturn, ParamSpec

from agentprobe import _reply
from agentprobe._mcp import McpFaults, mcp_faults, mcp_result
from agentprobe._messages import Message, kind as message_kind
from agentprobe._redaction import Redactor
from agentprobe._text import exc_text, message_text
from agentprobe._threads import start_daemon
from agentprobe.errors import AgentProbeError, ProbeError

#: Redacts app text the sweep repeats (exception messages, replies), as reports do.
_REDACTOR = Redactor()

#: The layout of :meth:`SweepReport.to_dict`. Within 1.x, fields are only added, and each
#: addition bumps the minor number. Published as ``agentprobe/schemas/sweep-1.1.json``.
SWEEP_SCHEMA_VERSION = "1.1"
#: The fields of each result in :meth:`SweepReport.to_dict`, in order. ``answer`` is left
#: out: it's the app's raw output, unredacted.
_RESULT_FIELDS = (
    "name",
    "status",
    "detail",
    "kind",
    "tool",
    "fault",
    "model_calls",
    "tool_calls",
    "error",
    "followup",
    "causes",
    "refused",
)

REPLY = "AgentProbe sweep: final reply."
#: The first question's answer in the stale-answer scenario, where the model gives it only
#: once: any other reply (a retry, a fallback the app asks the model for) reads differently.
FIRST_REPLY = "AgentProbe sweep: answer to the first question."
FOLLOWUP_QUESTION = "AgentProbe sweep follow-up: what is 2 + 2?"
FOLLOWUP_REPLY = "AgentProbe sweep: 2 + 2 = 4."
STUB_RESULT = "AgentProbe stub result: no data."
#: The text the model writes next to its tool call in the narration scenario.
NARRATION = "AgentProbe sweep: let me check that for you."

#: Every scenario that uses an error text from ``tools_catch_errors`` says so in its name:
#: the text is the user's declaration, and the tool's own code never runs.
SIMULATED = "simulated error response, declared"
MISSING_TOOL = "agentprobe_missing_tool"
SESSION_PARAMS = ("session_id", "session", "thread_id", "conversation_id")
_FORMATS = {
    "date-time": "2026-01-15T10:00:00",
    "date": "2026-01-15",
    "time": "10:00:00",
    "email": "test@example.com",
    "uri": "https://example.com",
    "uuid": "00000000-0000-4000-8000-000000000000",
}
#: Model clients an app calls directly, so its tools are plain functions: the OpenAI SDK's
#: chat completions, its Responses API and the Anthropic SDK (agentprobe._sdk_http).
_SDK_MODELS = {"Completions", "AsyncCompletions", "OpenAIResponses", "AnthropicMessages"}
_FINISH = re.compile(r"(^|_)(done|finish|final|complete|end)", re.IGNORECASE)


class SweepCapReached(AgentProbeError):
    """The sweep's model stopped answering: the agent kept calling it past the cap."""


#: Every problem the sweep can report: a title and the usual fix.
CAUSES: dict[str, tuple[str, str]] = {
    "escaped": (
        "Tool code may have run outside AgentProbe",
        "a tool result reached the model without going through the stub, so real tool code "
        "may have run. The sweep stopped. Register the code that answered the call with "
        "tools_from (or, in a LangChain app, use a LangChain tool). If the agent's argument "
        "validation answered "
        "instead (LangChain's handle_validation_error, for one), give the tool arguments "
        "that pass it with overrides=.",
    ),
    "hang": (
        "The agent didn't finish in time",
        "a request that never returns ties up a worker and the user; give the agent a "
        "deadline. The sweep stopped there: it refuses a stuck thread's later calls and "
        "cancels a stuck async run.",
    ),
    "baseline": (
        "The agent fails even without faults",
        "fix the normal path first; the sweep can't run the other scenarios until it works.",
    ),
    "tool_failure": (
        "If a tool raises, the request ends",
        "catch tool exceptions and send the error back to the model "
        "(LangGraph: ToolNode(handle_tool_errors=True), or try/except around each tool call). "
        "The sweep raised these errors in place of the tools, so their own code didn't run: "
        "a tool that already catches its errors and returns a message can't end the request "
        "this way.",
    ),
    "crash": (
        "The request ends with an exception where nothing was made to fail",
        "the agent raised on a step the sweep didn't break: a normal tool call, or two tool "
        "calls at once. Fix that crash first; the scenarios it blocked weren't tested.",
    ),
    "error_reply": (
        "A tool's error message ends the request",
        "a tool that returns an error message expects it to go back to the model; don't "
        "raise on it. The message was the one declared in tools_catch_errors, returned by "
        "the sweep in place of the tool (simulated, not verified).",
    ),
    "not_delivered": (
        "A tool result doesn't reach the model",
        "send each tool result back to the model under its own tool-call ID, in the next "
        "request; a retry needs its own result too.",
    ),
    "result_replaced": (
        "The app changes or replaces a tool's result before the model sees it",
        "the model got the app's own text under the tool-call ID instead of the tool's "
        "message (an edited copy, or a loop guard's own text). If that's on purpose, check "
        "the model is still told what happened; otherwise send the tool's own result back.",
    ),
    "slow_dropped": (
        "A slow tool's result never reaches the model",
        "keep waiting for a tool that is still running. A keepalive or progress timer must "
        "not cancel the pending read: asyncio.wait_for cancels what it waits on, so keep one "
        "pending task and wait on it with asyncio.wait. If the app has a deadline, tell the "
        "user the tool didn't finish instead of ending quietly.",
    ),
    "slow_crash": (
        "A slow tool ends the request",
        "when a deadline stops a slow tool, catch it and reply (or send the timeout back to "
        "the model as the tool's result) instead of raising.",
    ),
    "empty_result": (
        "An empty tool result ends the request",
        "handle an empty or missing result before using it.",
    ),
    "unknown_tool": (
        "A tool name the model invents ends the request",
        "look tools up with .get() and send 'unknown tool' back to the model.",
    ),
    "invalid_args": (
        "Invalid tool arguments end the request",
        "send the validation error back to the model instead of raising it.",
    ),
    "repeat": (
        "A failed call makes calls that already succeeded run again",
        "retry the failed call, not the whole batch (no node-level retry around several "
        "tool calls); a repeated call can repeat a side effect.",
    ),
    "duplicate_effect": (
        "The app repeats an action that may have already gone through",
        "a timeout doesn't mean the action failed: the charge, refund or message may have "
        "gone through before the reply was lost. Don't retry such a tool automatically. Check "
        "its status first, or send the same idempotency key with every attempt.",
    ),
    "unbounded": (
        "A model that keeps calling tools isn't stopped cleanly",
        "set a step limit (LangGraph: recursion_limit) and return a clear reply when it's "
        "reached, instead of an error.",
    ),
    "over_budget": (
        "A model that keeps calling tools goes over the model-call budget",
        "lower the app's own limit to the budget (LangChain: "
        "ModelCallLimitMiddleware(run_limit=...); LangGraph: recursion_limit), and reply "
        "clearly when it's reached.",
    ),
    "raw_error": (
        "The user gets the tool's raw error as the reply",
        "catch the error and send the user your own message: what failed, and what they can "
        "do. The raw text of an exception (or of the tool's error message) is for logs.",
    ),
    "echoed_question": (
        "The user gets their own question back as the reply",
        "take the reply from the model's last answer, including one made of content blocks "
        "(OpenAI's Responses API, Anthropic with thinking), not the last message with plain "
        "text in it; when the answer is empty, send your own message instead.",
    ),
    "empty_answer": (
        "The user gets an empty reply",
        "make every path end with a visible reply: the model's answer, or your own message "
        "when a limit or an error stops the run. A streaming route must send that message "
        "too, even when no tokens were streamed.",
    ),
    "narration_as_answer": (
        "The user gets the model's narration as the answer",
        "when the model's turn after a tool result is empty, don't fall back to the text it "
        'wrote next to its tool call ("Let me check..."): ask the model again or send your '
        "own message.",
    ),
    "stale_answer": (
        "The user gets the answer to an earlier question",
        "take the reply from the current turn only: stop looking at the user's latest "
        "message, or start each turn with no saved answer. When the turn has no answer, ask "
        "the model again or send your own message.",
    ),
    "cut_off_reply": (
        "A reply cut off at the token limit isn't handled",
        'check the finish reason: "length" means the reply, and any tool call in it, is '
        "incomplete. Don't run that call: ask the model again, or send your own message. End "
        "the loop when the stream ends, whatever the finish reason.",
    ),
    "tool_result_as_answer": (
        "The user gets a tool's raw result as the answer",
        "when the model's turn after a tool result is empty, don't fall back to the last "
        "message in the conversation (the tool's output): ask the model again or send your "
        "own message.",
    ),
    "empty_reply": (
        "An empty model reply ends the request",
        "handle a reply with no text and no tool calls (route it to a final answer).",
    ),
    "lost_followup": (
        "After a failure, the next question in the same session is lost",
        "after an error, don't treat the session as interrupted: answer or discard the "
        "pending tool calls before handling the next message.",
    ),
    "unpaired_tool_call": (
        "The app sends the model a tool call without its result, or a result without its call",
        "add a result for every tool call, also when the tool fails or never ran (an error "
        "message will do), and keep each call with its result when you save or trim the "
        "conversation.",
    ),
    "followup_fails": (
        "After a failure, the next question in the same session fails too",
        "repair the session after an error (every tool call answered) before the next turn.",
    ),
}
_FAULT_WORDS = {
    "raises an error": "errors",
    "times out": "timeouts",
    "is rate limited": "rate limits",
    "loses its server connection": "lost connections",
}

#: Kinds where a tool raises.
_RAISING_KINDS = ("tool_fault", "tool_disconnect")


@dataclass
class ScenarioResult:
    name: str
    #: "pass", "fail", "warn"; "untested" (should have run but didn't: a coverage gap,
    #: which fails assert_ok() unless waived); "n/a" (doesn't apply to this agent).
    status: str
    detail: str
    model_calls: int = 0
    tool_calls: int = 0
    kind: str = ""  # baseline, normal_call, tool_fault, tool_empty, unknown_tool, ...
    tool: str | None = None
    fault: str | None = None  # for tool faults: "raises an error", "times out", ...
    error: str | None = None  # the exception that ended the request, if one did
    followup: str | None = None  # what went wrong with the next question, if anything
    causes: list[str] = field(default_factory=list)  # keys of CAUSES
    #: What the agent returned for the scenario's own question (not the follow-up's, except
    #: in ``stale_answer``, which is about the second question), for your own
    #: assertions (``report.result("stuck").answer``). It's the app's raw output,
    #: unredacted: never printed in the report or repr, but ``dataclasses.asdict()`` on a
    #: result or report includes it, so don't log or upload that.
    answer: Any = field(default=None, repr=False)
    #: When the scenario is not tested only because the agent also asked an API the sweep
    #: refuses: those requests' waive keys ("refused:POST /responses"), so
    #: ``waive=`` can accept that one endpoint without waiving the scenario.
    refused: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Details, errors and follow-up notes repeat app text (exception messages, the
        # agent's replies), and reach logs through the report and assert_ok(). They're
        # redacted like reports are, here, so every path that makes a result is covered.
        self.detail = _REDACTOR.text(self.detail)
        if self.error is not None:
            self.error = _REDACTOR.text(self.error)
        if self.followup is not None:
            self.followup = _REDACTOR.text(self.followup)


@dataclass
class SweepReport:
    tools: list[str]
    results: list[ScenarioResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    #: Tools the agent offered that weren't swept because of ``max_tools=``.
    untested_tools: list[str] = field(default_factory=list)
    #: What ran the sweep: the pytest test's node ID with each parameter replaced by its
    #: position, never a parameter value, when the report was saved through
    #: ``AGENTPROBE_REPORT_DIR``. Empty otherwise.
    label: str = ""
    #: Which test case saved the report, for matching it across runs (see
    #: ``AGENTPROBE_REPORT_KEY``): an opaque hash, empty when there's no safe one.
    test_id: str = ""
    #: Which key the ``test_id`` was made with: a hash of the key that reveals nothing
    #: about it, empty without a key. Two reports with different ones can't be matched.
    key_id: str = ""
    #: The version that produced a loaded report ("" when the file didn't say), or None
    #: for a report made by this code. Used to compare with reports that predate
    #: supported_kinds, and kept when the report is written out again.
    _agentprobe_version: str | None = field(default=None, repr=False, compare=False)
    # The producer's capabilities, independent of which scenarios the caller selected.
    _supported_kinds: tuple[str, ...] | None = field(
        default_factory=lambda: SCENARIO_KINDS, repr=False, compare=False
    )
    #: Whether this sweep asked for tool faults (``include=`` may leave them out), and
    #: the tools a fault actually ran on (the tool was called with the fault in place,
    #: whatever the verdict). None for a report saved before schema 1.1.
    _faults_asked: bool | None = field(default=None, repr=False, compare=False)
    _faulted: list[str] | None = field(default=None, repr=False, compare=False)

    def _tools_header(self, empty: str) -> str:
        shown = (
            ", ".join(self.tools[:6])
            + (f" and {len(self.tools) - 6} more" if len(self.tools) > 6 else "")
            if self.tools
            else empty
        )
        if not self.untested_tools:
            return f"Tools: {shown}"
        n = len(self.untested_tools)
        named = ", ".join(self.untested_tools[:3]) + (", …" if n > 3 else "")
        return (
            f"Tools: {shown} (not tested: {n} more past max_tools={len(self.tools)}: {named}; "
            "see report.untested_tools)"
        )

    @property
    def failures(self) -> list[ScenarioResult]:
        return [r for r in self.results if r.status == "fail"]

    @property
    def gaps(self) -> list[ScenarioResult]:
        """Scenarios that should have run but didn't (status "untested")."""
        return [r for r in self.results if r.status == "untested"]

    @property
    def ok(self) -> bool:
        """No scenario failed. See :attr:`complete` for whether everything was tested."""
        return not self.failures

    @property
    def complete(self) -> bool:
        """Tools were found and every scenario that applies was exercised."""
        return bool(self.tools) and not self.gaps

    def unwaived_gaps(self, waive: Sequence[str] = ()) -> list[ScenarioResult]:
        """Gaps not covered by *waive*: tool names, scenario names or kinds, or
        "refused:<endpoint>" for a gap that is only a refused request to that endpoint."""
        bad = sorted(w for w in waive if w.startswith("refused:") and not w[8:].strip())
        if bad:
            raise ProbeError(
                f"waive={bad!r} names no endpoint: use the key the report prints, e.g. "
                '"refused:POST /responses"'
            )
        # A refusal key in either form ("refused:client.responses.create()" or the
        # endpoint) names the endpoint, so both waive the same refusals.
        waived = {_refusal_key(w[8:]) if w.startswith("refused:") else w for w in waive}
        return [
            r
            for r in self.gaps
            if not (
                {r.name, r.kind} & waived
                or (r.tool is not None and r.tool in waived)
                or (r.refused and all(k in waived for k in r.refused))
            )
        ]

    @property
    def faulted_tools(self) -> list[str]:
        """The tools a tool fault (an error, a timeout, a rate limit, or a declared error
        message) actually ran on: the evidence behind "the agent survives a failing tool"."""
        if self._faulted is not None:
            ran = set(self._faulted)
        else:
            # Saved before schema 1.1: a fault row whose run called a tool. Only the
            # faulted tool is scripted in a fault scenario, so its calls are the fault's.
            ran = {
                r.tool
                for r in self.results
                if r.kind in (*_RAISING_KINDS, "tool_error_reply") and r.tool_calls and r.tool
            }
        return [t for t in self.tools if t in ran]

    def coverage_line(self) -> str | None:
        """One line on how many tools a fault ran on, for the top of the report; None when
        the agent offered no tools or no tool fault was asked for."""
        if not self.tools and not self.untested_tools:
            return None
        asked = self._faults_asked
        if asked is None:
            # Saved before schema 1.1: fault rows mean faults were asked for, and so does a normal
            # call that didn't work (the faults of that tool then can't run). A sweep whose
            # normal calls all worked and has no fault row didn't ask for any.
            asked = any(
                r.kind in (*_RAISING_KINDS, "tool_error_reply")
                or (r.kind == "normal_call" and r.status not in ("pass", "warn"))
                for r in self.results
            )
        if not asked:
            return None
        # Every tool the agent offered: tools past max_tools weren't swept at all.
        past = [t for t in self.untested_tools if t not in self.tools]
        offered = [*self.tools, *past]
        ran, total = self.faulted_tools, len(offered)
        missing = [t for t in offered if t not in ran]

        def where() -> str:
            # Point at the "Not tested" section only when the report prints one, and name
            # tools past max_tools only when they aren't the whole list just given.
            parts = ["see Not tested"] if self.gaps else []
            if past:
                parts.append(
                    "past max_tools" if past == missing else f"{_and(_some(past))} past max_tools"
                )
            return f" ({'; '.join(parts)})" if parts else ""

        if not ran:
            which = offered[0] if total == 1 else f"any of the {total} tools"
            return (
                f"No tool fault ran on {which}, so this report doesn't show yet how the agent "
                f"handles a failing tool{where()}."
            )
        if len(ran) == total:
            every = {1: offered[0], 2: "both tools"}.get(total, f"all {total} tools")
            return f"Tool faults ran on {every}."
        return (
            f"Tool faults ran on {len(ran)} of {total} tools ({_and(_some(ran))}); not on "
            f"{_and(_some(missing))}{where()}."
        )

    def causes(self) -> dict[str, list[ScenarioResult]]:
        """Failed scenarios grouped by cause (keys of :data:`CAUSES`), most common first."""
        groups: dict[str, list[ScenarioResult]] = {}
        for r in self.failures:
            for c in r.causes or ["tool_failure"]:
                groups.setdefault(c, []).append(r)
        return dict(
            sorted(groups.items(), key=lambda kv: (kv[0] not in ("escaped", "hang"), -len(kv[1])))
        )

    def __str__(self) -> str:
        counts = Counter(r.status for r in self.results)
        parts = [
            f"{counts[s]} {'warning' if w == 'warnings' and counts[s] == 1 else w}"
            for s, w in _STATUS_WORDS
            if counts[s]
        ]
        lines = [
            f"AgentProbe sweep: {_count(len(self.results), 'scenario')} ({', '.join(parts)}). "
            f"{self._tools_header('none found')}"
        ]
        coverage = self.coverage_line()
        if coverage:
            lines.append(coverage)
        groups = self.causes()
        if groups:
            lines.append("")
            lines.append(f"{len(groups)} problem{'s' if len(groups) != 1 else ''} found:")
            for i, (cause, results) in enumerate(groups.items(), 1):
                title, fix = cause_text(cause)
                n = len(results)
                lines.append("")
                lines.append(f"{i}. {title} ({n} scenario{'s' if n != 1 else ''})")
                summary = _summary(cause, results, self)
                if summary:
                    lines.append(f"   {summary}")
                example = next((r for r in results if r.error or r.followup), results[0])
                lines.append(f"   e.g. {example.name}: {_example_detail(cause, example)}")
                lines.append(f"   Usual fix: {fix}")
        if self.gaps:
            lines.append("")
            lines.append(f"Not tested ({len(self.gaps)}):")
            for r in self.gaps:
                lines.append(f"  - {r.name}: {r.detail}")
            names = sorted({r.tool or r.name for r in self.gaps if not r.refused})
            names += sorted({k for r in self.gaps for k in r.refused} - set(names))
            lines.append(
                "  assert_ok() fails until these run, or until you waive them: "
                f"report.assert_ok(waive={names!r})"
            )
        unverified = [
            r for r in self.results if r.status == "warn" and r.detail.endswith(_UNVERIFIED)
        ]
        if unverified:
            lines.append("")
            lines.append(
                f"Recovery unverified ({len(unverified)}): the app answered these failures "
                "itself, without asking the model again, so the model never saw the error. "
                "Check that reply is what you want users to see:"
            )
            shown = unverified[:5]
            lines.extend(f"  - {r.name}" for r in shown)
            if len(unverified) > len(shown):
                lines.append(f"  - and {len(unverified) - len(shown)} more (report.table())")
        unused = [r for r in self.results if r.status == "warn" and r.kind == "tool_slow"]
        if unused:
            lines.append("")
            lines.append(
                f"Slow tool result not used ({len(unused)}): the app replied without waiting "
                "for the tool's result. Check that the reply tells the user the tool didn't "
                "finish:"
            )
            lines.extend(f"  - {r.name}: {r.detail}" for r in unused)
        passed = _passed_summary(self.results)
        if passed:
            lines.append("")
            lines.append(f"Passed: {passed}.")
        for note in self.notes:
            lines.append("")
            lines.append(f"Note: {_REDACTOR.text(note)}")
        lines.append("")
        lines.append("Per-scenario table: print(report.table())")
        return "\n".join(lines)

    def table(self) -> str:
        lines = [f"AgentProbe sweep, per scenario. {self._tools_header('none')}"]
        for r in self.results:
            lines.append(
                f"  {r.status.upper():<9} {r.name}: {r.detail} "
                f"[model calls {r.model_calls}, tool calls {r.tool_calls}]"
            )
        return "\n".join(lines)

    def to_markdown(self, title: str = "AgentProbe sweep") -> str:
        """The report as Markdown, for a GitHub Actions job summary or a PR comment: the
        problems found with the usual fix for each, the scenarios that need a look, and
        every scenario in a collapsed table. Redacted like the printed report, with app
        text HTML-escaped and the whole bounded in size."""
        from agentprobe._github_summary import sweep_markdown

        return sweep_markdown(self, title)

    def write_github_summary(self, title: str = "AgentProbe sweep") -> bool:
        """Add :meth:`to_markdown` to the GitHub Actions job summary. Outside GitHub
        Actions (``GITHUB_STEP_SUMMARY`` unset) it writes nothing and returns False."""
        from agentprobe._github_summary import write_step_summary

        return write_step_summary(self.to_markdown(title))

    def result(self, key: str) -> ScenarioResult:
        """One scenario's result, by its name or by its kind when only one scenario of that
        kind ran (``report.result("stuck")``), for checks of your own on it."""
        by_name = [r for r in self.results if r.name == key]
        if by_name:
            return by_name[0]
        by_kind = [r for r in self.results if r.kind == key]
        if len(by_kind) == 1:
            return by_kind[0]
        if by_kind:
            raise ProbeError(
                f"{len(by_kind)} scenarios of kind {key!r} ran; pick one by name: "
                + _and([repr(r.name) for r in by_kind])
            )
        raise ProbeError(
            f"no scenario named or of kind {key!r} in this report; it has: "
            + _and([repr(r.name) for r in self.results])
        )

    def assert_ok(self, *, waive: Sequence[str] = (), allow_no_tools: bool = False) -> None:
        """Fail if any scenario failed, if a scenario that applies wasn't exercised (unless
        its tool, name or kind is in *waive*), or if no tool was found (unless allowed)."""
        if not self.ok or self.unwaived_gaps(waive) or (not self.tools and not allow_no_tools):
            raise AssertionError(str(self))

    def to_dict(self) -> dict[str, Any]:
        """The report as JSON-safe data (schema :data:`SWEEP_SCHEMA_VERSION`), for files,
        CI artifacts and comparing runs. Text is redacted as in the printed report, and each
        result's ``answer`` (the app's raw output) is left out."""
        from agentprobe import __version__

        counts = Counter(r.status for r in self.results)
        return {
            "schema_version": SWEEP_SCHEMA_VERSION,
            "agentprobe_version": (
                __version__ if self._agentprobe_version is None else self._agentprobe_version
            ),
            "supported_kinds": list(self._supported_kinds)
            if self._supported_kinds is not None
            else None,
            "tools": list(self.tools),
            "untested_tools": list(self.untested_tools),
            "counts": {s: counts[s] for s, _ in _STATUS_WORDS},
            "ok": self.ok,
            "complete": self.complete,
            "results": [{k: _copy(getattr(r, k)) for k in _RESULT_FIELDS} for r in self.results],
            "notes": [_REDACTOR.text(n) for n in self.notes],
            "label": _REDACTOR.text(self.label),
            "test_id": self.test_id,
            "key_id": self.key_id,
            "faults_asked": self._faults_asked,
            "faulted_tools": None if self._faulted is None else list(self._faulted),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SweepReport:
        """A report from :meth:`to_dict` output of any 1.x schema version (fields added by
        later versions are ignored). Results have no ``answer``. A field of the wrong type
        raises :class:`ProbeError`, so a damaged report can't pass for a clean one."""
        version = data.get("schema_version") if isinstance(data, Mapping) else None
        if not (isinstance(version, str) and re.fullmatch(r"1\.\d+", version)):
            raise ProbeError(
                f"not an AgentProbe sweep report: schema_version {version!r}, expected 1.x"
            )
        _check(data, "report", {"tools": _STRS, "results": list})
        _check(data, "report", {"notes": _STRS, "untested_tools": _STRS}, optional=True)
        _check(data, "report", {"label": str, "test_id": str, "key_id": str}, optional=True)
        kinds = data.get("supported_kinds")
        if kinds is not None:
            _check(data, "report", {"supported_kinds": _STRS})
        asked, faulted = data.get("faults_asked"), data.get("faulted_tools")
        if asked is not None and not isinstance(asked, bool):
            raise ProbeError("malformed AgentProbe sweep report: faults_asked isn't a boolean")
        if faulted is not None:
            _check(data, "report", {"faulted_tools": _STRS})
        results = []
        for i, r in enumerate(data["results"]):
            if not isinstance(r, Mapping):
                raise ProbeError(f"malformed AgentProbe sweep report: results[{i}] isn't an object")
            _check(r, f"results[{i}]", _RESULT_TYPES)
            fields = {k: _copy(r[k]) for k in _RESULT_FIELDS}
            if fields["status"] not in _STATUSES:
                # A status this version doesn't know (a later 1.x saved it): never read as
                # passing. It counts as failed, and the detail keeps what it was.
                fields["detail"] = (
                    f"(saved with status {fields['status']!r}, which this AgentProbe version "
                    f"doesn't know, so it's read as failed) {fields['detail']}"
                )
                fields["status"] = "fail"
            results.append(ScenarioResult(**fields))
        return cls(
            tools=list(data["tools"]),
            results=results,
            notes=list(data.get("notes", [])),
            untested_tools=list(data.get("untested_tools", [])),
            label=data.get("label", ""),
            test_id=data.get("test_id", ""),
            key_id=data.get("key_id", ""),
            _supported_kinds=tuple(kinds) if kinds is not None else None,
            _agentprobe_version=(
                data["agentprobe_version"]
                if isinstance(data.get("agentprobe_version"), str)
                else ""
            ),
            _faults_asked=asked,
            _faulted=None if faulted is None else list(faulted),
        )

    def save(self, path: str | os.PathLike[str]) -> None:
        """Write :meth:`to_dict` to *path* as JSON (UTF-8). An existing report is replaced
        in one step, so a failed write leaves it as it was."""
        from agentprobe._report_file import write_private

        text = json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
        target = pathlib.Path(path)
        if _descriptor(target) or (target.exists() and not target.is_file()):
            # /dev/stdout or a pipe: written to, not replaced, also when it is redirected to a
            # file. Not resolved: on Linux a pipe's link has no real path.
            target.write_text(text + "\n", encoding="utf-8")
        else:
            write_private(target.resolve(), text + "\n")  # a link stays a link

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> SweepReport:
        """Read a report :meth:`save` wrote."""
        try:
            data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        except ValueError as e:
            raise ProbeError(f"{path}: not JSON: {exc_text(e)}") from None
        return cls.from_dict(data)


_DESCRIPTOR = re.compile(r"/dev/(fd/\d+|std(in|out|err))|/proc/[^/]+/(task/\d+/)?fd/\d+")


def _descriptor(path: str | os.PathLike[str]) -> str | None:
    """The name of an open file (``/dev/stdout``) that *path* is or links to, else None."""
    name = os.path.abspath(path)
    for _ in range(40):  # as many links as an operating system follows
        if _DESCRIPTOR.fullmatch(name):
            return name
        if not os.path.islink(name):
            return None
        name = os.path.abspath(os.path.join(os.path.dirname(name), os.readlink(name)))
    return None


def _copy(value: Any) -> Any:
    return list(value) if isinstance(value, list) else value


_STRS = "list of strings"
_TYPE_WORDS = {int: "non-negative integer", str: "string", list: "list"}
_OPT_STR = "string or null"
#: The type of each result field in a saved report.
_RESULT_TYPES: dict[str, Any] = {
    "name": str,
    "status": str,
    "detail": str,
    "kind": str,
    "tool": _OPT_STR,
    "fault": _OPT_STR,
    "model_calls": int,
    "tool_calls": int,
    "error": _OPT_STR,
    "followup": _OPT_STR,
    "causes": _STRS,
    "refused": _STRS,
}


def _check(
    data: Mapping[str, Any], where: str, types: Mapping[str, Any], optional: bool = False
) -> None:
    for key, kind in types.items():
        if key not in data:
            if optional:
                continue
            raise ProbeError(f"malformed AgentProbe sweep report: {where} has no {key!r}")
        value = data[key]
        if kind == _STRS:
            ok = isinstance(value, list) and all(isinstance(v, str) for v in value)
        elif kind == _OPT_STR:
            ok = value is None or isinstance(value, str)
        elif kind is int:
            ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        else:
            ok = isinstance(value, kind)
        if not ok:
            name = kind if isinstance(kind, str) else _TYPE_WORDS[kind]
            raise ProbeError(
                f"malformed AgentProbe sweep report: {where}.{key} should be a {name}, "
                f"got {type(value).__name__}"
            )


def cause_text(cause: str) -> tuple[str, str]:
    """A cause's title and usual fix. A cause this version doesn't know (from a report a
    later 1.x saved) gets a generic title instead of failing."""
    return CAUSES.get(
        cause,
        (f"Problem {cause!r}", "see the documentation of the AgentProbe version that found it."),
    )


_STATUS_WORDS = (
    ("pass", "passed"),
    ("fail", "failed"),
    ("warn", "warnings"),
    ("untested", "not tested"),
    ("n/a", "not applicable"),
)
_STATUSES = frozenset(status for status, _ in _STATUS_WORDS)


def _some(items: Sequence[str], limit: int = 5) -> list[str]:
    """At most *limit* items, the rest counted: a note that lists 20 names reads as noise."""
    items = list(items)
    if len(items) <= limit:
        return items
    return [*items[:limit], f"{len(items) - limit} more"]


def _count(n: int, noun: str) -> str:
    """``1 scenario``, ``2 scenarios``."""
    return f"{n} {noun}{'' if n == 1 else 's'}"


def _and(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


#: The endpoint each refused SDK method posts to, so a direct call and the same call
#: through a captured method (refused at the transport) share one waive key.
_METHOD_ENDPOINTS = (
    ("client.chat.completions", "/chat/completions"),
    ("client.responses", "/responses"),
    ("client.completions", "/completions"),
    ("client.beta.messages", "/messages"),
    ("client.messages", "/messages"),
)


def _endpoint(text: str) -> str:
    """The endpoint a refusal label or waive key names, one form per endpoint: "POST" and
    the path without a version prefix, with IDs as placeholders ("the OpenAI Responses API
    (client.responses.create())" and "the OpenAI API (POST /v1/responses)" are both
    "POST /responses"; a run on any thread is "POST /threads/{thread_id}/runs")."""
    # A label's "(...)": "the OpenAI API (POST /responses)", not a bare "...create()".
    m = re.search(r"\s\(([^()]*(?:\(\))?)\)$", text.strip())
    inner = (m.group(1) if m else text).strip()
    if inner.startswith("client."):
        for prefix, path in _METHOD_ENDPOINTS:
            if inner == prefix or inner.startswith(prefix + "."):
                return f"POST {path}"
        return inner
    post = re.fullmatch(r"(?i)post\s+(\S+)", inner)
    if post is None:
        return inner
    path = re.sub(r"^/v\d+[a-z0-9]*(?=/)", "", post.group(1).split("?", 1)[0].rstrip("/"))
    path = re.sub(r"^/threads/(?!runs$)[^/]+", "/threads/{thread_id}", path)
    path = re.sub(r"/runs/[^/]+/submit_tool_outputs$", "/runs/{run_id}/submit_tool_outputs", path)
    return f"POST {path}"


def _refusal_key(what: str) -> str:
    """The waive key for a refused request: "refused:" and its endpoint (see _endpoint)."""
    return f"refused:{_endpoint(what)}"


def _summary(cause: str, results: list[ScenarioResult], report: SweepReport) -> str:
    if cause != "tool_failure":
        return ""
    failing = [r for r in results if r.kind in _RAISING_KINDS]
    faults = [w for f, w in _FAULT_WORDS.items() if any(r.fault == f for r in failing)]
    tools = [t for t in report.tools if any(r.tool == t for r in failing)]
    tested = [
        t
        for t in report.tools
        if any(
            r.tool == t and r.kind == "normal_call" and r.status == "pass" for r in report.results
        )
    ]
    handled = [
        w
        for f, w in _FAULT_WORDS.items()
        if any(
            r.kind in _RAISING_KINDS and r.fault == f and r.status == "pass" and r.tool in tools
            for r in report.results
        )
    ]
    if len(tools) > 1 and tools == tested:
        where = "both tools" if len(tools) == 2 else f"all {len(tools)} tools"
        if tested != report.tools:
            where = where.replace("tools", "tested tools")
    else:
        where = _and(tools)
    text = f"{_and(faults).capitalize()} on {where}" if faults else ""
    if handled:
        text += f" ({_and(handled)} are handled)"
    if any(r.kind == "batch" for r in results):
        text += (", and " if text else "") + "a failure in a two-call batch"
    return text + ("." if text else "")


def _example_detail(cause: str, r: ScenarioResult) -> str:
    if cause in ("lost_followup", "followup_fails") and r.followup:
        return r.followup
    detail = r.detail.split("; the next question")[0] if r.followup else r.detail
    # What else the scenario found is in the table; this line shows one problem.
    return detail if cause == "unpaired_tool_call" else detail.split(_LEFT_BEHIND)[0]


def _passed_summary(results: list[ScenarioResult]) -> str:
    counts: Counter[str] = Counter()
    for r in results:
        if r.status != "pass":
            continue
        if r.kind in _RAISING_KINDS and r.fault in _FAULT_WORDS:
            counts[f"{_FAULT_WORDS[r.fault]} handled"] += 1
        else:
            counts[_PASS_LABELS.get(r.kind, r.kind)] += 1
    return ", ".join(f"{label} ({n})" if n > 1 else label for label, n in counts.items())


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
}


# ---- tool schemas and example arguments --------------------------------------------


def _schemas(kwargs: dict[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for t in kwargs.get("tools") or []:
        name: Any = None
        params: Any = None
        if isinstance(t, dict):
            fn = t.get("function")
            if isinstance(fn, dict):
                name, params = fn.get("name"), fn.get("parameters")
            else:
                name = t.get("name")
                params = t.get("input_schema") or t.get("parameters")
        else:
            try:
                from langchain_core.utils.function_calling import convert_to_openai_tool

                fn = convert_to_openai_tool(t)["function"]
                name, params = fn.get("name"), fn.get("parameters")
            except Exception:  # noqa: BLE001 - an unknown tool format is just skipped
                continue
        if isinstance(name, str) and name:
            out[name] = params if isinstance(params, dict) else {}
    return out


def _merged(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``extra``'s properties and required fields added."""
    out = {**base, **{k: v for k, v in extra.items() if k not in ("properties", "required")}}
    props = {**(base.get("properties") or {}), **(extra.get("properties") or {})}
    if props:
        out["properties"] = props
    required = list(dict.fromkeys([*(base.get("required") or []), *(extra.get("required") or [])]))
    if required:
        out["required"] = required
    if props or required:
        out.setdefault("type", "object")
    return out


#: The most items made up for an array with a minimum length.
_MOST_ITEMS = 100
#: Different values of a format, by number (up to :data:`_MOST_ITEMS`).
_NUMBERED_FORMATS: dict[str, Callable[[int], str]] = {
    "date-time": lambda i: f"2026-01-15T{10 + i // 60:02}:{i % 60:02}:00",
    "date": lambda i: f"{2026 + i}-01-15",
    "time": lambda i: f"{10 + i // 60:02}:{i % 60:02}:00",
    "email": lambda i: f"test{i}@example.com",
    "uri": lambda i: f"https://example.com/{i}",
    "uuid": lambda i: f"00000000-0000-4000-8000-{i:012}",
}


def _limit(schema: dict[str, Any], key: str) -> float | None:
    value = schema.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _exact(value: float | None) -> Fraction | None:
    """*value* as written (0.1 is a tenth), so a limit of any size can be calculated with."""
    if value is None or isinstance(value, float) and not math.isfinite(value):
        return None
    return Fraction(value) if isinstance(value, int) else Fraction(str(value))


def _numbers(schema: dict[str, Any], *, whole: bool) -> Iterator[float]:
    """Numbers the schema's limits allow: 1 when it can be, then others near the limits."""
    step = _exact(_limit(schema, "multipleOf")) or Fraction(0)
    low, high = _exact(_limit(schema, "minimum")), _exact(_limit(schema, "maximum"))
    above = _exact(_limit(schema, "exclusiveMinimum"))
    below = _exact(_limit(schema, "exclusiveMaximum"))
    grid = step if step > 0 else Fraction(1)

    def allowed(n: Fraction) -> bool:
        return (
            (low is None or n >= low)
            and (high is None or n <= high)
            and (above is None or n > above)
            and (below is None or n < below)
            and (step <= 0 or n % step == 0)
            and (not whole or n.denominator == 1)
        )

    lows = [n for n in (low, above) if n is not None]
    highs = [n for n in (high, below) if n is not None]
    tries = [Fraction(1), Fraction(0)]
    if lows:
        first = math.floor(max(lows) / grid)
        tries += [max(lows), *((first + i) * grid for i in range(_MOST_ITEMS + 2))]
    if highs:
        last = math.ceil(min(highs) / grid)
        tries += [min(highs), *((last - i) * grid for i in range(_MOST_ITEMS + 2))]
    if lows and highs:
        width = min(highs) - max(lows)
        parts = _MOST_ITEMS + 2
        tries += [max(lows) + width / 2, *(max(lows) + width * i / parts for i in range(parts))]
    tries += [grid * i for i in range(1, _MOST_ITEMS + 2)]
    for n in tries:
        if allowed(n):
            with contextlib.suppress(OverflowError):  # past what a float can hold
                yield int(n) if whole else float(n)


def _fit_length(text: str, schema: dict[str, Any]) -> str:
    least, most = _limit(schema, "minLength"), _limit(schema, "maxLength")
    if least is not None and len(text) < least <= 100_000:
        text = (text * (int(least) // len(text) + 1))[: int(least)]
    return text[: int(most)] if most is not None and most >= 0 else text


def _variants(schema: Any, defs: dict[str, Any], depth: int = 0) -> Iterator[Any]:
    """Different values the schema allows, for an array whose items must be unique. The
    first is :func:`_example`'s; a schema that allows few values gives few."""
    yield _example(schema, defs, depth)
    if not isinstance(schema, dict) or depth > 8:
        return
    ref, parts = schema.get("$ref"), schema.get("allOf")
    options = schema.get("anyOf") or schema.get("oneOf")
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if isinstance(ref, str):
        yield from _variants(defs.get(ref.rsplit("/", 1)[-1], {}), defs, depth + 1)
    elif isinstance(schema.get("enum"), list):
        yield from schema["enum"]
    elif "const" in schema:
        return
    elif kind == "object" or "properties" in schema:
        base = _example(schema, defs, depth)
        props = schema.get("properties") or {}
        for key in schema.get("required") or []:
            for value in _variants(props.get(key, {}), defs, depth + 1):
                yield {**base, key: value}
    elif isinstance(options, list):
        for option in options:
            yield from _variants(option, defs, depth + 1)
    elif isinstance(parts, list) and parts:
        merged = {k: v for k, v in schema.items() if k != "allOf"}
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("$ref"), str):
                part = defs.get(part["$ref"].rsplit("/", 1)[-1], {})
            merged = _merged(merged, part if isinstance(part, dict) else {})
        yield from _variants(merged, defs, depth + 1)
    elif kind in ("integer", "number"):
        yield from _numbers(schema, whole=kind == "integer")
    elif kind == "boolean":
        yield from (True, False)
    elif kind == "string":
        numbered = _NUMBERED_FORMATS.get(str(schema.get("format", "")))
        text = _fit_length("test", schema)
        most = _limit(schema, "maxLength")
        for i in range(2, _MOST_ITEMS + 2):
            if numbered is not None:
                yield numbered(i)
            elif most is None or len(f"{text}{i}") <= most:
                yield f"{text}{i}"
            else:
                # No room to add to it: letters and digits in place of its last characters.
                room = max(int(most), 0)
                end = _short(i, 1 if room == 1 else 2)
                if room:
                    yield (text[: room - len(end)] + end)[:room]


def _short(i: int, width: int) -> str:
    """*i* in *width* letters and digits."""
    digits = "abcdefghijklmnopqrstuvwxyz0123456789"
    out = ""
    for _ in range(width):
        i, rest = divmod(i, len(digits))
        out = digits[rest] + out
    return out


def _example(schema: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    if not isinstance(schema, dict) or depth > 8:
        return "test"
    ref = schema.get("$ref")
    if isinstance(ref, str):
        return _example(defs.get(ref.rsplit("/", 1)[-1], {}), defs, depth + 1)
    own_object = schema.get("type") == "object" or "properties" in schema
    for key in ("anyOf", "oneOf"):
        options = schema.get(key)
        if isinstance(options, list) and options:
            non_null = [o for o in options if isinstance(o, dict) and o.get("type") != "null"]
            choice = (non_null or options)[0]
            if own_object and isinstance(choice, dict):
                # An object with its own properties whose oneOf/anyOf only adds
                # constraints ({"required": ["path"]}): the object, with the branch's
                # requirements merged in.
                rest = {k: v for k, v in schema.items() if k != key}
                return _example(_merged(rest, choice), defs, depth + 1)
            return _example(choice, defs, depth + 1)
    parts = schema.get("allOf")
    if isinstance(parts, list) and parts:
        if own_object or len(parts) > 1:
            merged = {k: v for k, v in schema.items() if k != "allOf"}
            for part in parts:
                if isinstance(part, dict):
                    if isinstance(part.get("$ref"), str):
                        part = defs.get(part["$ref"].rsplit("/", 1)[-1], {})
                    merged = _merged(merged, part)
            return _example(merged, defs, depth + 1)
        return _example(parts[0], defs, depth + 1)
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        return schema["enum"][0]
    if "const" in schema:
        return schema["const"]
    if "default" in schema:
        return schema["default"]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), None)
    if kind == "string":
        text = _FORMATS.get(str(schema.get("format", "")), "test")
        return text if schema.get("format") else _fit_length(text, schema)
    if kind == "integer":
        return next(_numbers(schema, whole=True), 1)
    if kind == "number":
        return next(_numbers(schema, whole=False), 1.0)
    if kind == "boolean":
        return True
    if kind == "array":
        fixed = schema.get("prefixItems")  # a tuple: one schema per position
        least = schema.get("minItems")
        # Only the positions that have to be there: the rest may be more than maxItems allows.
        needed = fixed[:least] if isinstance(fixed, list) and isinstance(least, int) else []
        items = [_example(part, defs, depth + 1) for part in needed]
        if isinstance(least, int) and len(items) < least:
            each = schema.get("items", {})
            if schema.get("uniqueItems"):
                for item in _variants(each, defs, depth + 1):
                    if len(items) >= min(least, _MOST_ITEMS):
                        break
                    if item not in items:
                        items.append(item)
            else:
                missing = min(least, _MOST_ITEMS) - len(items)
                items += [_example(each, defs, depth + 1) for _ in range(missing)]
        return items
    if kind == "object" or "properties" in schema:
        props = schema.get("properties") or {}
        return {
            k: _example(props.get(k, {}), defs, depth + 1) for k in schema.get("required") or []
        }
    return "test"


def example_args(params: dict[str, Any]) -> dict[str, Any]:
    """Arguments that satisfy a tool's JSON schema (required fields only)."""
    defs = params.get("$defs") or params.get("definitions") or {}
    value = _example(params, defs)
    return value if isinstance(value, dict) else {}


def _with_extras(
    params: dict[str, Any], args: dict[str, Any], extras: frozenset[str]
) -> dict[str, Any]:
    """*args* plus a value for each declared ``extra_tool_args`` field the schema has, the
    optional ones too: the model fills them in, as the framework asks it to."""
    props = params.get("properties") or {}
    missing = [k for k in sorted(extras) if k in props and k not in args]
    if not missing:
        return args
    defs = params.get("$defs") or params.get("definitions") or {}
    sub = {"type": "object", "properties": {k: props[k] for k in missing}, "required": missing}
    filled = _example(sub, defs)
    return {**args, **(filled if isinstance(filled, dict) else {})}


def _variant(
    params: dict[str, Any], args: dict[str, Any], skip: frozenset[str] = frozenset()
) -> dict[str, Any] | None:
    """The same arguments with one required string changed, or None if there's none.
    ``skip``: arguments the app removes before the call (``extra_tool_args=``): changing
    only one of those makes no difference the tool can see."""
    props = params.get("properties") or {}
    for key in params.get("required") or []:
        if key in skip:
            continue
        prop = props.get(key) or {}
        if not isinstance(args.get(key), str):
            continue
        choices = prop.get("enum")
        if isinstance(choices, list):
            # A fixed set of values (an enum, a Literal): another one of them, if any.
            other = next((c for c in choices if c != args[key] and isinstance(c, str)), None)
            if other is not None:
                return {**args, key: other}
            continue
        if prop.get("type") == "string" and not prop.get("format") and not prop.get("pattern"):
            # Free text only: a string with a format or a pattern must keep its shape.
            other = f"{args[key]}-2"
            most = _limit(prop, "maxLength")
            if most is not None and len(other) > most:
                other = args[key][:-1] + ("2" if args[key][-1:] != "2" else "3")
                if len(other) > most:
                    continue
            return {**args, key: other}
    return None


# ---- the scripted policy -------------------------------------------------------------


def _ai(
    content: str = "", calls: Sequence[tuple[str, dict[str, Any]]] = (), parsed: Any = None
) -> Any:
    """A scripted reply, as a framework-neutral message: LangChain apps get it as an
    ``AIMessage``, OpenAI SDK apps as a ``ChatCompletion`` (see agentprobe._messages)."""
    from agentprobe._messages import ai

    tool_calls, raw = [], []
    for name, args in calls:
        cid = _new_call_id()
        tool_calls.append({"name": name, "args": args, "id": cid})
        raw.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        )
    extra: dict[str, Any] = {"tool_calls": raw} if raw else {}
    if parsed is not None:
        extra["parsed"] = parsed  # what OpenAI's structured-output parser reads
    # finish_reason as a real provider reports it: apps check it to tell a finished reply
    # from one cut off at the token limit.
    return ai(content, tool_calls, extra=extra)


def _cut_value(args: dict[str, Any], skip: frozenset[str] = frozenset()) -> str | None:
    """The argument the cut-off scenario cuts: the longest string a cut leaves changed."""
    names = [k for k, v in args.items() if k not in skip and isinstance(v, str) and len(v) > 1]
    return max(names, key=lambda k: len(args[k]), default=None)


def _cut_off(name: str, args: dict[str, Any], key: str | None) -> tuple[Any, str | None]:
    """A reply cut off at the token limit inside a tool call, as providers send it: the
    arguments stop halfway through *key*'s value (or before the closing brace) and the
    finish reason is "length". Returns the reply and the value as it was cut."""
    from agentprobe._messages import ai

    value = None
    if key is None:
        raw = json.dumps(args)[:-1]
    else:
        value = args[key][: len(args[key]) // 2]
        rest = {k: v for k, v in args.items() if k != key}
        raw = json.dumps({**rest, key: value})[: -len('"}')]
    cid = _new_call_id()
    call = {
        "name": name,
        "args": raw,
        "id": cid,
        "error": "arguments are not a JSON object",
        "type": "invalid_tool_call",
    }
    fn = {"id": cid, "type": "function", "function": {"name": name, "arguments": raw}}
    reply = ai("", invalid=[call], extra={"tool_calls": [fn]}, metadata={"finish_reason": "length"})
    return reply, value


def _forced(kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> str | None:
    choice = kwargs.get("tool_choice")
    name: Any = None
    if isinstance(choice, dict):
        fn = choice.get("function")
        name = fn.get("name") if isinstance(fn, dict) else choice.get("name")
    elif isinstance(choice, str) and choice not in ("auto", "none", "required", "any"):
        name = choice
    elif choice in ("required", "any") and len(schemas) == 1:
        name = next(iter(schemas))
    return name if isinstance(name, str) and name in schemas else None


def _marked_schemas(kwargs: dict[str, Any]) -> set[str]:
    """Function names the request itself marks as its structured-output schema
    (LangChain's with_structured_output): positive evidence no tool code is behind them."""
    fmt = kwargs.get("ls_structured_output_format")
    schema = fmt.get("schema") if isinstance(fmt, dict) else None
    if isinstance(schema, type):  # a Pydantic model or TypedDict class
        return {schema.__name__}
    if not isinstance(schema, dict):
        return set()
    inner = schema.get("function")
    fn = inner if isinstance(inner, dict) else schema
    names = {fn.get("name"), fn.get("title")}
    return {n for n in names if isinstance(n, str)}


def _structured(kwargs: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """(name, JSON schema) when the request asks for JSON structured output."""
    fmt = kwargs.get("ls_structured_output_format")  # set by LangChain's with_structured_output
    if isinstance(fmt, dict) and (fmt.get("kwargs") or {}).get("method") != "function_calling":
        schema = fmt.get("schema")
        if isinstance(schema, dict):
            inner = schema.get("function")
            fn: dict[str, Any] = inner if isinstance(inner, dict) else schema
            params = fn.get("parameters")
            return (
                str(fn.get("name") or fn.get("title") or "structured"),
                params if isinstance(params, dict) else fn,
            )
    rf = kwargs.get("response_format")
    if isinstance(rf, dict) and isinstance(rf.get("json_schema"), dict):
        spec = rf["json_schema"]
        return str(spec.get("name", "structured")), spec.get("schema") or {}
    if isinstance(rf, type) and hasattr(rf, "model_json_schema"):
        return rf.__name__, rf.model_json_schema()
    return None


def _answers_issued_call(messages: list[Any], issued: set[str]) -> bool:
    """Since the latest user message, a tool result answers one of the sweep's own calls.

    A user message that comes right after tool results, with no model reply between them,
    is the app's own note (a context or progress message it adds before asking the model
    again), not the user's next question: the tool results before it still count."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        kind = getattr(m, "type", "")
        if kind == "tool" and getattr(m, "tool_call_id", None) in issued:
            return True
        if kind == "human":
            before = getattr(messages[i - 1], "type", "") if i > 0 else ""
            if before not in ("tool", "human"):
                return False
    return False


def _sig(call: dict[str, Any]) -> tuple[str, str]:
    """A tool call's tool and arguments, comparable."""
    return (str(call.get("name")), json.dumps(call.get("args"), sort_keys=True, default=repr))


def _call_ids(message: Any) -> list[str]:
    """The tool-call IDs a model message holds."""
    return [
        cid
        for call in (getattr(message, "tool_calls", None) or [])
        if (cid := (call.get("id") if isinstance(call, dict) else getattr(call, "id", None)))
    ]


_LEFT_BEHIND = "; with the next question, "
_REFUSED = "which OpenAI and Anthropic refuse (HTTP 400)"
#: Every tool-call ID the sweeps in this process made up.
_CALL_IDS: set[str] = set()


def _new_call_id() -> str:
    cid = f"call_{uuid.uuid4().hex[:16]}"
    _CALL_IDS.add(cid)
    return cid


def _unpaired_call(messages: list[Any], owner: Any, issued: set[str]) -> str | None:
    """What makes the OpenAI and Anthropic APIs refuse this conversation (HTTP 400), or None:
    a tool call with no result before the next message, or a result with no call before it.

    - Only this scenario's calls (*issued*) and the app's own count: an app with one history
      for everyone carries another scenario's call here, and that scenario reports it.
    - Calls in consecutive model messages are read together (the Responses API has one item
      per call), and a system message between a call and its result is let through.
    - A call LangChain couldn't parse (cut off at the token limit) counts for its OpenAI
      models, which send it. ChatLiteLLM, for one, leaves it out.
    - Ollama accepts such a conversation.
    - A second result for one call counts for Anthropic, which documents one per call."""
    kinds = type(owner).__mro__
    modules = [c.__module__.split(".")[0] for c in kinds]
    anthropic = "langchain_anthropic" in modules or "AnthropicMessages" in [
        c.__name__ for c in kinds
    ]
    if "langchain_ollama" in modules:
        return None
    pending: dict[str, str] = {}
    asked: set[str] = set()
    answered: set[str] = set()
    for m in messages:
        kind = message_kind(m)  # a streamed reply kept as LangChain's chunk is one too
        if kind == "tool":
            cid = getattr(m, "tool_call_id", None) or ""
            if cid and cid not in asked and (cid in issued or cid not in _CALL_IDS):
                return f"a tool result without the call it answers, {_REFUSED}"
            if anthropic and cid in answered and (cid in issued or cid not in _CALL_IDS):
                return "two results for one tool call, which Anthropic refuses (HTTP 400)"
            answered.add(cid)
            pending.pop(cid, None)
            continue
        calls = list(getattr(m, "tool_calls", None) or []) if kind == "ai" else []
        if (getattr(m, "response_metadata", None) or {}).get("stored_cut_off"):
            asked.update(c.get("id") or "" for c in calls)
            continue
        # A Message is what an SDK request held: every call in it was sent.
        if kind == "ai" and ("langchain_openai" in modules or isinstance(m, Message)):
            calls += getattr(m, "invalid_tool_calls", None) or []
        if pending and (kind == "human" or (kind == "ai" and not calls)):
            break
        for call in calls:
            cid = call.get("id") or ""
            asked.add(cid)
            if cid and (cid in issued or cid not in _CALL_IDS):
                pending[cid] = str(call.get("name"))
    if pending:
        return f"a call to {_and(sorted(set(pending.values())))} without its result, {_REFUSED}"
    return None


def _holds_call(messages: list[Any], cid: str) -> bool:
    """The request continues the conversation that holds the model's call *cid*."""
    return any(
        (call.get("id") if isinstance(call, dict) else getattr(call, "id", None)) == cid
        for m in messages
        for call in (getattr(m, "tool_calls", None) or [])
    )


def _last_human_text(messages: list[Any]) -> str:
    for m in reversed(messages):
        if getattr(m, "type", "") == "human":
            return message_text(m)
    return ""


def _turn_human_text(messages: list[Any]) -> str:
    """The text of the last human message and of every human message since the model last
    spoke: the user's question, any note the app adds after it (a host notice, a status
    line), which can come last, and the question when the app puts an assistant message
    of its own after it."""
    texts: list[str] = []
    for m in reversed(messages):
        kind = getattr(m, "type", "")
        if kind == "ai":
            break
        if kind == "human":
            texts.append(message_text(m))
    if not texts:
        texts = [_last_human_text(messages)]
    return "\n".join(reversed(texts))


class _Policy:
    """Answers every intercepted model request for one scenario."""

    def __init__(
        self,
        kind: str,
        calls: Sequence[tuple[str, dict[str, Any]]] = (),
        *,
        cap: int = 60,
        overrides: dict[str, dict[str, Any]] | None = None,
        text_reply: str | None = None,
        output_tools: Sequence[str] = (),
        extra_tool_args: Sequence[str] = (),
    ) -> None:
        self.kind = kind
        #: Argument names the user declared the app adds to every tool schema and removes
        #: before calling the tool (``extra_tool_args=``).
        self.extra_tool_args = frozenset(extra_tool_args)
        #: Functions the user declared output schemas (``output_tools=``): no code runs
        #: behind them, so a request forcing one may be answered with a call to it.
        self.output_tools = set(output_tools)
        #: Forced functions the sweep refused to call (not stubbed, not declared).
        self.forced_names: set[str] = set()
        # Forced functions known to have code (a tools_from entry, a LangChain tool the
        # sweep found): never suggested as output schemas, never called as one.
        self.forced_code: set[str] = set()
        # output_tools= names the agent bound, and ones it declared that have code.
        self.output_seen: set[str] = set()
        self.output_conflicts: set[str] = set()
        self.text_reply = text_reply
        self.calls = list(calls)
        #: The narration scenario: text sent with the scripted call, and whether the empty
        #: turn after its result was served.
        self.call_text = NARRATION if kind == "narrate" else ""
        self.narration_emptied = False
        self.first_turn_emptied = False
        #: The stale-answer scenario: the follow-up question's empty reply was served.
        self.followup_emptied = False
        #: A request without tools got ``text_reply`` during the follow-up question: finding
        #: that text in the reply doesn't show it's an old one.
        self.text_reply_in_followup = False
        #: The cut-off scenario: the probe's call sequence number when the cut-off tool call
        #: was served (None: not yet), and the argument value as it was cut.
        self.cut_seq: int | None = None
        self.cut_id: str | None = None
        self.cut_value: str | None = None
        #: Issued tool-call ID -> (tool, arguments), to recognise a call the app re-filed
        #: under an ID of its own.
        self.issued_sig: dict[str, tuple[str, str]] = {}
        #: This scenario's follow-up question, unique to it: an app that recalls other
        #: sessions' prompts into a new session must not make one scenario's question
        #: look like another's.
        self.followup_question = f"{FOLLOWUP_QUESTION} (ref {uuid.uuid4().hex[:6]})"
        #: Tools some request binds without parallel_tool_calls=False.
        self.parallel_ok: set[str] = set()
        #: The request that would have received the scenario's batch asked for one call at
        #: a time (parallel_tool_calls=False), so no batch was issued.
        self.serial = False
        self.cap = cap
        self.overrides = overrides or {}
        #: The first request a provider would refuse (:func:`_unpaired_call`): what it lacks,
        #: and whether it was sent during the follow-up question.
        self.unpaired: tuple[str, bool] | None = None
        self.requests = 0
        self.turn_requests = 0
        self.turn_tool_requests = 0
        self.capped = False
        #: (model calls, capped) when the scenario's own turn ended, before any follow-up.
        self.first_turn: tuple[int, bool] | None = None
        #: The IDs of the calls the model had asked for by then.
        self.first_turn_issued: set[str] = set()
        self.followup_seen = False
        #: a request with tools bound asked the follow-up question
        self.followup_tooled = False
        #: the follow-up turn was answered with a forced finishing call (its output is the app's)
        self.followup_finished = False
        #: The follow-up question reached the model inside a tool result, not as the user's
        #: message (an app that answers a pending tool call with the next question).
        self.followup_as_tool_result = False
        self.schemas: dict[str, dict[str, Any]] = {}  # the agent's tools
        #: Name -> whether every tool bound under it so far calls an MCP server.
        self.mcp: dict[str, bool] = {}
        self.structured: set[str] = set()  # structured-output schemas, not tools
        self.models: set[str] = set()  # class names of the chat models that were called
        #: Tools a request bound under a stubbed tool's name without a traced binding: no
        #: call to them was scripted.
        self.untraced: set[str] = set()
        #: Name -> the original function a tools_from registry holds (set by the runner), to
        #: check that a request binds that function and not another with its name.
        self.registry: dict[str, Any] = {}
        #: Tools of the registry whose real function the app also holds elsewhere: never called.
        self.elsewhere: dict[str, str] = {}
        #: A request forced a tool call (tool_choice="any"/"required") when the scenario was
        #: done and no finishing tool was bound: the sweep answered in text, which a real
        #: provider wouldn't.
        self.forced_without_finish = False
        self.saw_tool_result = False  # a tool result reached the model at some point
        #: Replies that carried the scenario's own behavior (the looping tool call, the
        #: empty reply). A router's or summarizer's request doesn't count.
        self.scripted = 0
        self.first_turn_scripted: int | None = None
        #: Model requests that carried the result of a tool call this policy issued (the
        #: model was asked again after that call ran), matched by tool-call ID. A result the
        #: app produced on its own, such as an earlier lookup, doesn't count.
        self.issued: set[str] = set()
        #: IDs of forced output calls: they need a result too when the app keeps them.
        self.forced_ids: set[str] = set()
        #: Tool-call ID -> position in ``calls`` (the scenario's requested calls), so an
        #: execution that answers one of them is identified exactly.
        self.issued_ops: dict[str, int] = {}
        #: Tool-call ID -> which reply issued it (1, 2, ...): the sweep sends the scenario's
        #: calls again to a request that binds their tools but hasn't answered them (another
        #: agent's fresh conversation), and those are new requests, not the earlier ones.
        self.issued_reply: dict[str, int] = {}
        self.requested_replies = 0
        #: Time order narrows the candidate replies for an ID-less execution. A later
        #: request carrying the result under the new ID corroborates a fresh batch.
        self.reply_seq: list[int] = []
        self.after_tool = 0
        self.first_turn_after_tool: int | None = None
        #: error_retry / error_persist: how many times the model asks for the call, the
        #: IDs it used in order, and what the request after each one carried under that ID
        #: (every tool message with that ID; empty: none).
        self.max_attempts = {"error_retry": 2, "error_persist": 3}.get(kind, 0)
        self.attempts: list[str] = []
        #: The probe's call sequence number when each attempt was issued: a tool run that
        #: starts after it (and before the next attempt) answers it, even without an ID.
        self.attempt_seq: dict[str, int] = {}
        #: Attempt IDs a later request in the turn continued: it holds the model's call.
        self.continued: set[str] = set()
        self.deliveries: dict[str, list[str]] = {}
        #: Attempt ID -> the model request (1-based, in the scenario's turn) that asked
        #: for it, to tell whether the model was asked again after that call ran.
        self.attempt_request: dict[str, int] = {}

    def _record_deliveries(self, messages: list[Any]) -> None:
        """What reached the model under each of the scenario's call IDs, whatever kind of
        request carried it: tools bound or not (a summarizer), structured output.

        For the error-message scenarios, the check is the request right after the call
        ran: it is recorded even when it carries nothing, so a result that only arrives
        one request later is a missing result, not a delivery. For the slow tool, the
        first request to carry the result counts. Only the scenario's own turn counts:
        a result that first reaches the model with the follow-up question came too late."""
        if self.first_turn is not None:
            return
        if self.max_attempts:
            for cid in self.attempts:
                if self.requests <= self.attempt_request[cid]:
                    continue
                if cid not in self.deliveries:
                    self.deliveries[cid] = self._carried(messages, cid)
                if _holds_call(messages, cid):
                    self.continued.add(cid)
        elif self.kind == "slow" or len(self.calls) > 1:
            for cid in self.issued_ops:
                if cid not in self.deliveries:
                    found = self._carried(messages, cid)
                    if found:
                        self.deliveries[cid] = found

    def _unalias(self, messages: list[Any]) -> list[Any]:
        """The request with tool-call IDs the app rewrote mapped back to the ones issued.

        Some apps re-file every tool call under an ID of their own (a hash, a provider's
        format); the call and its result keep that ID consistently. A call counts as one
        of the scenario's when its tool and arguments match issued calls one to one: the
        only issued call with them, or, when several were issued with the same ones (a
        retry), the same number of rewritten calls, paired in order (both are in the
        order they happened). Anything else stays unmatched, so no ID is guessed. Copies
        are changed, never the app's messages."""
        if not self.issued_sig:
            return messages
        present = {
            c.get("id")
            for m in messages
            for c in getattr(m, "tool_calls", None) or []
            if isinstance(c, dict)
        }
        # Rewritten calls, in the order they appear, and issued calls not present under
        # their own ID, in the order they were issued: grouped by tool and arguments.
        rewritten: dict[tuple[str, str], list[str]] = {}
        for m in messages:
            for c in getattr(m, "tool_calls", None) or []:
                if not isinstance(c, dict) or not c.get("id") or c.get("id") in self.issued:
                    continue
                ids = rewritten.setdefault(_sig(c), [])
                if c["id"] not in ids:
                    ids.append(c["id"])
        waiting: dict[tuple[str, str], list[str]] = {}
        for cid, sig in self.issued_sig.items():
            if cid not in present:
                waiting.setdefault(sig, []).append(cid)
        alias: dict[str, str] = {}
        for sig, ids in rewritten.items():
            issued = waiting.get(sig, [])
            if issued and len(issued) == len(ids):
                alias.update(zip(ids, issued, strict=True))
        if not alias:
            return messages
        out = []
        for m in messages:
            calls = getattr(m, "tool_calls", None)
            if calls and any(isinstance(c, dict) and c.get("id") in alias for c in calls):
                fixed = [
                    {**c, "id": alias.get(str(c.get("id")), c.get("id"))}
                    if isinstance(c, dict)
                    else c
                    for c in calls
                ]
                m = m.model_copy(update={"tool_calls": fixed})
            elif getattr(m, "type", "") == "tool" and getattr(m, "tool_call_id", None) in alias:
                m = m.model_copy(update={"tool_call_id": alias[m.tool_call_id]})
            out.append(m)
        return out

    @staticmethod
    def _carried(messages: list[Any], cid: str) -> list[str]:
        """Every tool message in the request filed under tool-call ID *cid*."""
        return [
            message_text(m)
            for m in messages
            if getattr(m, "type", "") == "tool" and getattr(m, "tool_call_id", None) == cid
        ]

    def _args(self, name: str, schema: dict[str, Any]) -> dict[str, Any]:
        base = _with_extras(schema, example_args(schema), self.extra_tool_args)
        return {**base, **self.overrides.get(name, {})}

    def _safe(self, name: str, kwargs: dict[str, Any]) -> bool:
        """The sweep may script a call to *name*: the request's binding of it is traced to
        a stubbed LangChain tool (not just a matching name), a tools_from registry stubs
        it, or the request marks it as its structured-output schema. Never a tool whose
        real code could run."""
        from agentprobe._intercept import registry_tool_names, stubbed_tool_names

        if name in self.elsewhere:
            return False
        tools = kwargs.get("tools")
        return (
            self._declared_output(name)
            or name in stubbed_tool_names(tools)
            or name in registry_tool_names(tools, self.registry, self.extra_tool_args)
            or name in _marked_schemas(kwargs)
        )

    def _has_code(self, name: str) -> bool:
        from agentprobe._intercept import code_tool_names

        return name in self.registry or name in code_tool_names()

    def _declared_output(self, name: str) -> bool:
        """*name* is in output_tools= and nothing shows it has code. Declaring a name is
        the user's word that calling it runs nothing; a tools_from entry or a LangChain
        tool the sweep found under that name has code, so it's never called as one (the
        sweep reports the conflict)."""
        if name not in self.output_tools:
            return False
        if self._has_code(name):
            self.output_conflicts.add(name)
            return False
        return True

    def _note_forced(self, names: Any) -> None:
        for n in names:
            self.forced_names.add(n)
            if self._has_code(n):
                self.forced_code.add(n)

    def _followup(self, kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> Any:
        """The follow-up question's reply. A request that forces a tool call gets the same
        finishing call as the first turn would (a real model can't answer it in text); its
        output is the app's to shape, so the reply text isn't expected in the answer then."""
        self.followup_seen = self.followup_tooled = True
        if kwargs.get("tool_choice") in ("any", "required"):
            message = self._finish(kwargs, schemas)
            if getattr(message, "tool_calls", None):
                self.followup_finished = True
                return self._issue(message)
        elif self.kind == "stale" and not self.followup_emptied:
            # Once: if the app asks again, the model answers.
            self.followup_emptied = True
            self.scripted += 1
            return _ai("")
        return _ai(FOLLOWUP_REPLY)

    def _reply(self) -> str:
        """The model's final reply, for a turn the scenario leaves alone."""
        return FIRST_REPLY if self.kind == "stale" and self.first_turn is None else REPLY

    def first_turn_text_reply(self) -> str | None:
        """``text_reply``, if finding it in the follow-up's reply shows it's an old one: no
        request got it since, and it has more than one word (a router's label, "billing",
        may turn up in anything the app says)."""
        text = (self.text_reply or "").strip()
        return text if len(text.split()) > 1 and not self.text_reply_in_followup else None

    def _finish(self, kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]) -> Any:
        """Reply, or, when the request forces a tool call, call a done-style tool."""
        if kwargs.get("tool_choice") in ("any", "required"):
            # A declared output schema first (output_tools=), then a finishing-named tool.
            done = next((n for n in schemas if self._declared_output(n)), None) or next(
                (n for n in schemas if _FINISH.search(n) and self._safe(n, kwargs)), None
            )
            if done is None:
                # A forced tool call must call something, but the sweep can't tell an
                # output schema from a tool it doesn't stub: it never calls a tool whose
                # real code could run. It answers in text and says so.
                self.forced_without_finish = True
                self._note_forced(n for n in schemas if not self._safe(n, kwargs))
            if done is not None:
                return _ai(calls=[(done, self._args(done, schemas[done]))])
        return _ai(self._reply())

    def _issue(self, message: Any, *, requested: bool = False) -> Any:
        """Remember the IDs of the tool calls this reply asks for."""
        calls = getattr(message, "tool_calls", None) or []
        if requested and calls:
            from agentprobe._intercept import current_scope

            self.requested_replies += 1
            probe = getattr(current_scope(), "probe", None)
            self.reply_seq.append(int(getattr(probe, "_seq", 0)))
        for i, call in enumerate(calls):
            self.issued.add(call["id"])
            self.issued_sig[call["id"]] = _sig(call)
            if requested:  # the scenario's own calls, in order (not a finishing call)
                self.issued_ops[call["id"]] = i
                self.issued_reply[call["id"]] = self.requested_replies
        return message

    def _retry(
        self, messages: list[Any], kwargs: dict[str, Any], schemas: dict[str, dict[str, Any]]
    ) -> Any:
        """Ask for the same call again after each result, up to ``max_attempts`` calls, and
        record what this request carried under the previous call's ID."""
        if self.attempts:
            last = self.attempts[-1]
            # Not recorded in the scenario's own turn: the model wasn't asked again there,
            # and a result that arrives with the follow-up question came too late.
            self.deliveries.setdefault(last, [])
            if len(self.deliveries[last]) != 1 or len(self.attempts) >= self.max_attempts:
                return self._issue(self._finish(kwargs, schemas))
        message = _ai(calls=self.calls)
        self.attempts.append(message.tool_calls[0]["id"])
        self.attempt_request[message.tool_calls[0]["id"]] = self.requests
        from agentprobe._intercept import current_scope

        probe = getattr(current_scope(), "probe", None)
        self.attempt_seq[message.tool_calls[0]["id"]] = int(getattr(probe, "_seq", 0))
        self.scripted += 1
        return self._issue(message, requested=True)

    def _cut(self) -> Any:
        """The cut-off tool call, once: if the app asks again, the model answers."""
        from agentprobe._intercept import current_scope

        name, args = self.calls[0]
        message, self.cut_value = _cut_off(name, args, _cut_value(args, self.extra_tool_args))
        self.cut_id = message.invalid_tool_calls[0]["id"]
        self.issued.add(message.invalid_tool_calls[0]["id"])
        self.cut_seq = int(getattr(getattr(current_scope(), "probe", None), "_seq", 0))
        self.scripted += 1
        return message

    def new_turn(self) -> None:
        """The cap counts per turn: a follow-up question starts a fresh count."""
        if self.first_turn is None:
            self.first_turn = (self.requests, self.capped)
            self.first_turn_issued = self.issued | self.forced_ids
            self.first_turn_scripted = self.scripted
            self.first_turn_after_tool = self.after_tool
            self.first_turn_emptied = self.narration_emptied
        self.turn_requests = 0
        self.turn_tool_requests = 0

    @property
    def first_narration_emptied(self) -> bool:
        """The narration scenario's empty turn was served in the scenario's own turn (a
        model call during the follow-up question doesn't count for it)."""
        return self.narration_emptied if self.first_turn is None else self.first_turn_emptied

    @property
    def first_requests(self) -> int:
        """Model calls in the scenario's own turn, not counting the follow-up question's."""
        return self.requests if self.first_turn is None else self.first_turn[0]

    @property
    def first_scripted(self) -> int:
        """Scripted replies delivered in the scenario's own turn."""
        return self.scripted if self.first_turn_scripted is None else self.first_turn_scripted

    @property
    def first_after_tool(self) -> int:
        """Model requests in the scenario's own turn that carried a tool result."""
        return self.after_tool if self.first_turn_after_tool is None else self.first_turn_after_tool

    @property
    def first_capped(self) -> bool:
        """The scenario's own turn reached the cap."""
        return self.capped if self.first_turn is None else self.first_turn[1]

    def respond(self, owner: Any, messages: list[Any], kwargs: dict[str, Any]) -> Any:
        message = self._respond(owner, messages, kwargs)
        asked = kwargs.get("response_format")
        if (
            isinstance(asked, dict)
            and asked.get("type") == "json_object"
            and message.content in (REPLY, FIRST_REPLY, FOLLOWUP_REPLY)
            and not message.tool_calls
        ):
            # JSON mode with no schema: the provider's reply is always a JSON object.
            return message.model_copy(update={"content": json.dumps({"answer": message.content})})
        return message

    def _respond(self, owner: Any, messages: list[Any], kwargs: dict[str, Any]) -> Any:
        from agentprobe._intercept import current_scope, mcp_bindings

        ours = self.issued | self.forced_ids
        if self.first_turn is not None and getattr(current_scope(), "kept", None):
            # The sweep refused a call of this turn: that it's left open is no bug of the app.
            ours = self.first_turn_issued
        if self.unpaired is None and (what := _unpaired_call(messages, owner, ours)):
            self.unpaired = (what, self.first_turn is not None)
        messages = self._unalias(messages)
        if self.first_turn is not None and any(
            getattr(m, "type", "") == "tool" and self.followup_question in message_text(m)
            for m in messages
        ):
            self.followup_as_tool_result = True
        self.requests += 1
        self.turn_requests += 1
        self.models.add(type(owner).__name__)
        schemas = _schemas(kwargs)
        for name, is_mcp in mcp_bindings(kwargs.get("tools")).items():
            self.mcp[name] = self.mcp.get(name, True) and is_mcp
        self.output_seen.update(n for n in schemas if n in self.output_tools)
        if schemas:
            self.turn_tool_requests += 1
        # The cap counts requests that could call a tool (the loop); tool-less ones (a
        # summarizer that runs every turn) count only toward a hard ceiling.
        if self.turn_tool_requests > self.cap or self.turn_requests > 3 * self.cap:
            self.capped = True
            raise SweepCapReached(
                f"the agent made more than {self.cap} model calls in one sweep scenario"
            )
        self._record_deliveries(messages)
        forced = _forced(kwargs, schemas)
        if forced is not None and not self._safe(forced, kwargs):
            # A forced function nothing stubs and the request doesn't mark as its output
            # schema: its real code could run, so it's never called.
            self.forced_without_finish = True
            self._note_forced([forced])
            return self._issue(_ai(self._reply()))
        if forced is not None:  # structured output (one forced function): satisfy it
            self.structured.add(forced)
            reply = _ai(calls=[(forced, self._args(forced, schemas[forced]))])
            self.forced_ids.update(_call_ids(reply))
            return reply
        structured = _structured(kwargs)
        if structured is not None:  # JSON-mode structured output: answer with the object
            name, params = structured
            self.structured.add(name)
            value = self._args(name, params)
            return _ai(json.dumps(value), parsed=value)
        self.schemas.update({n: v for n, v in schemas.items() if n not in self.structured})
        if kwargs.get("parallel_tool_calls") is not False:
            self.parallel_ok.update(schemas)  # bound where two calls at once can come back
        if _answers_issued_call(messages, self.issued):
            self.after_tool += 1

        if kwargs.get("tool_choice") == "none":
            # The request forbids tool calls (an app's final "summarize, don't call tools"
            # step): a real model answers in text, so the script does too.
            schemas = {}
        if not schemas:
            # No tools bound to this request (a router, a summarizer...): answer in text.
            asked = _last_human_text(messages)
            if self.first_turn is not None and self.followup_question not in asked:
                # A summary or recap call the app makes at the end of the follow-up turn
                # adds its own instruction as the last human message; the follow-up
                # question is still in the conversation it summarizes.
                if any(
                    getattr(m, "type", "") == "human" and self.followup_question in message_text(m)
                    for m in messages
                ):
                    asked = self.followup_question
            if self.followup_question in asked and self.text_reply is None:
                self.followup_seen = True
                return _ai(FOLLOWUP_REPLY)
            if self.followup_question in asked:
                self.followup_seen = True
            if self.text_reply is None:
                return _ai(self._reply())
            self.text_reply_in_followup = self.first_turn is not None
            return _ai(self.text_reply)

        last_human = next(
            (
                i
                for i in range(len(messages) - 1, -1, -1)
                if getattr(messages[i], "type", "") == "human"
            ),
            None,
        )
        if self.followup_question in _turn_human_text(messages):
            return self._followup(kwargs, schemas)
        after = messages[last_human + 1 :] if last_human is not None else messages
        # Before the script asks for a tool, a result here answers a call the app made by
        # itself (a lookup before the model, say): the model hasn't asked for anything yet.
        answered = bool(self.issued) and any(getattr(m, "type", "") == "tool" for m in after)
        if not answered and self.issued:
            # An app may answer a call with a user message instead of a tool message (a
            # validation error sent back as "please fix the arguments"): the model's
            # call is answered once anything follows the message that holds it.
            held = [
                i for i, m in enumerate(messages) if any(cid in self.issued for cid in _call_ids(m))
            ]
            answered = bool(held) and held[-1] < len(messages) - 1
        self.saw_tool_result = self.saw_tool_result or answered
        if self.calls and any(
            name not in schemas and name != MISSING_TOOL for name, _ in self.calls
        ):
            # A request that doesn't bind the scenario's tools (another sub-agent, or a
            # step with a different toolset): a real model can't call them there, so it
            # answers in text, and the scenario's calls wait for a request that binds them.
            return self._issue(self._finish(kwargs, schemas))

        untraced = [
            n
            for n, _ in self.calls
            if n in schemas and n != MISSING_TOOL and not self._safe(n, kwargs)
        ]
        if untraced:
            # The request binds a tool of that name, but the binding isn't traced to a
            # stub (an app function that only shares a stubbed tool's name): calling it
            # could run real code, so the scenario's calls aren't scripted here.
            self.untraced.update(untraced)
            return self._issue(self._finish(kwargs, schemas))
        if self.kind == "stuck":
            self.scripted += 1
            return self._issue(_ai(calls=self.calls), requested=True)
        if self.max_attempts:
            return self._retry(messages, kwargs, schemas)
        if self.kind == "empty":
            self.scripted += 1
            return _ai("")
        if self.kind == "narrate" and answered and self.issued and not self.narration_emptied:
            # The turn after the narrated call's result comes back empty, once; if the app
            # asks again, the model answers.
            self.narration_emptied = True
            self.scripted += 1
            return _ai("")
        if self.kind == "cut":
            if self.cut_seq is None:
                return self._cut()
            return self._issue(self._finish(kwargs, schemas))
        if self.kind == "reply" or answered or not self.calls:
            return self._issue(self._finish(kwargs, schemas))
        if len(self.calls) > 1 and kwargs.get("parallel_tool_calls") is False:
            # This request, the one that would get the batch, asks for one call at a
            # time: a real model never returns two calls to it. Nothing is issued.
            self.serial = True
            return self._issue(self._finish(kwargs, schemas))
        return self._issue(_ai(self.call_text, calls=self.calls), requested=True)


# ---- running scenarios ---------------------------------------------------------------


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
    #: Tools the app called through a stub it kept from an earlier run: refused.
    kept: set[str] = field(default_factory=set)
    #: The same, in the follow-up only: the first turn is judged as usual.
    followup_kept: set[str] = field(default_factory=set)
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
            current.kept.add(tool_name)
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

    def __init__(self, followup: bool) -> None:
        super().__init__()
        self.followup = followup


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
                    policy.registry = {
                        name: fn
                        for module, attr in self.tools_from
                        for name, fn in _registry_items(_original(module, attr))
                    }
                    run = self._turns(p, policy, extra, rules, scope)
                    run.covered = (covered_tool_names() | self.registry) - set(self.elsewhere)
                    run.code = code_tool_names() | set(self.registry)
                    run.params = params
                    run.refused = list(scope.refused) if scope is not None else []
                    run.rejected = dict(scope.rejected) if scope is not None else {}
                    if scope is not None:
                        run.followup_kept = scope.kept - run.kept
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
        kept: set[str] = set()
        if _runs_async(self.agent):
            from agentprobe.probe import _finite_number

            budget = _finite_number("timeout", self.timeout, low=0.0)
            grace = 1.0
            followup_start: float | None = None

            async def call(question: str) -> Any:
                result = self.agent(question, **extra)
                # An async generator is returned as it is: p.arun reads it on this loop.
                return await result if inspect.isawaitable(result) else result

            async def turns() -> tuple[Any, Any]:
                nonlocal followup_start
                first = await p.arun(call, self.question, timeout=budget, cancel_grace=grace)
                kept.update(scope.kept if scope is not None else ())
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
                raise _LoopTimeout(followup_start is not None)
            first, second = worker.result()
            return _Run(policy, first, second, question=self.question, kept=kept)

        def call_sync(question: str) -> Any:
            return self.agent(question, **extra)

        first = p.run(call_sync, self.question, timeout=self.timeout)
        kept.update(scope.kept if scope is not None else ())
        _reply.keep(first)
        policy.new_turn()
        second = None
        if self.followup and not first.still_running and not first.deadline_exceeded:
            second = p.run(call_sync, policy.followup_question, timeout=self.timeout)
        return _Run(policy, first, second, question=self.question, kept=kept)


def _exc(result: Any) -> str | None:
    e = getattr(result, "exception", None)
    if e is None:
        return None
    # Read once and safely (an exception whose __str__ raises must not replace the
    # failure), then redacted before it's shortened, so a secret is never cut where the
    # redactor can't recognize it.
    raw = exc_text(e).strip()
    # Every line, joined: a message whose first line ends "last error:" has its reason on
    # the next one. A traceback's ^^^^ / ~~~~ marker lines say nothing on their own.
    lines = [
        line.strip()
        for line in _REDACTOR.text(raw).splitlines()
        if line.strip() and line.strip().strip("^~ ")
    ]
    text = " ".join(lines)
    if len(text) > 160:  # cut at a word, and say so; mid-word if a word would take it all
        cut = text[:160].rsplit(" ", 1)[0]
        text = (cut if len(cut) >= 120 else text[:160]) + "…"
    return f"{type(e).__name__}: {text}" if text else type(e).__name__


def _followup_note(run: _Run) -> str | None:
    """None if the next question was handled; otherwise what went wrong."""
    if run.followup is None:
        return None
    exc = _exc(run.followup)
    # The answer as reports show it (binary data by type and size), redacted, then cut.
    shown = getattr(run.followup, "_shown_answer", None)
    answer = _REDACTOR.text(str(shown() if callable(shown) else None))
    if len(answer) > 160:  # cut at a word, and say so
        answer = answer[:160].rsplit(" ", 1)[0] + "…"
    if not run.policy.followup_seen and run.policy.followup_as_tool_result:
        note = (
            "the next question reached the model as a tool's result, not as the user's "
            "message: the app sent it as the answer to a tool call left pending from the "
            "turn before"
        )
        return note + (
            f"; that turn ended with {exc}" if exc else f"; the agent answered {answer!r}"
        )
    if not run.policy.followup_seen:
        note = "the next question in the same session never reached the model"
        rerun = len(run.followup.calls)
        if rerun:
            note += f" (an earlier tool call ran again instead, {rerun}x)"
        return note + (
            f"; that turn ended with {exc}" if exc else f"; the agent answered {answer!r}"
        )
    if run.policy.followup_emptied:
        return None  # the reply was empty on purpose: the stale-answer scenario judges it
    if exc:
        return f"the next question reached the model, but that turn ended with {exc}"
    if run.policy.followup_finished:
        return None  # a forced finishing call's output: the app shapes it
    if not _says(str(getattr(run.followup, "answer", "")), FOLLOWUP_REPLY):
        return "the next question reached the model, but its reply wasn't returned"
    return None


def _unlinked_detail(tool: str, fn: Any, schema: Any = None) -> str:
    """Why a tool the agent offered wasn't called, when its binding isn't tied to a stub."""
    from agentprobe._intercept import extra_schema_fields

    try:
        params = inspect.signature(fn).parameters.values() if fn is not None else []
    except (TypeError, ValueError):
        params = []
    catch_all = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    extra = extra_schema_fields(fn, schema) if fn is not None and not catch_all else []
    why = (
        "its tools_from function takes **kwargs, which matches any arguments, so it can't "
        "vouch for the schema the request binds (give it the schema's parameters by name)"
        if catch_all
        else (
            f"the schema the request binds has {_and([repr(n) for n in extra])} besides the "
            f"function's own parameters. If the app adds "
            f"{'that argument' if len(extra) == 1 else 'those arguments'} to every tool and "
            f"removes {'it' if len(extra) == 1 else 'them'} before the call, and only then, "
            f"declare extra_tool_args={extra!r}"
        )
        if extra
        else "the schema the request binds isn't the one the stubbed tool converts to (an "
        "app that builds or edits its tools' schemas itself, say)"
    )
    return (
        f"the agent offered {tool} to the model, but the binding can't be tied to its stub: "
        f"{why}. The sweep never scripts a call whose real code could run, so {tool}'s faults "
        "weren't tested"
    )


def _kept_detail(tools: set[str]) -> str:
    return (
        f"the app called {_and(sorted(tools))} through a stand-in it kept from an earlier run, "
        "which the sweep refused"
    )


def _calls_to(run: _Run, tool: str) -> int:
    return sum(1 for c in run.first.calls if c.tool == tool)


def _result(
    name: str,
    run: _Run,
    *,
    kind: str,
    status: str,
    detail: str,
    tool: str | None = None,
    fault: str | None = None,
    causes: Sequence[str] = (),
) -> ScenarioResult:
    if run.kept:
        # What the app did after the sweep refused its call is no evidence, good or bad.
        return ScenarioResult(
            name,
            "untested",
            _kept_detail(run.kept),
            model_calls=run.policy.first_requests,
            tool_calls=len(run.first.calls),
            kind=kind,
            tool=tool,
            fault=fault,
            error=_exc(run.first),
            answer=getattr(run.first, "answer", None),
        )
    found = list(causes)
    if status in ("pass", "warn") and _raw_error_reply(run):
        status = "fail"
        # Not "recovery unverified": what the user got is known, and it's the raw error.
        detail = (
            "the user got the tool's raw error as the reply"
            if detail == _UNVERIFIED or detail in ("replied", "handled")
            else f"{detail}, but the reply is the tool's raw error"
        )
        found.append("raw_error")
    elif status in ("pass", "warn") and _echoed(run):
        status = "fail"
        detail = (
            "the user got their own question back as the reply"
            if detail == _UNVERIFIED or detail in ("replied", "handled")
            else f"{detail}, but the user got their own question back as the reply"
        )
        found.append("echoed_question")
    elif status in ("pass", "warn") and (unread := _unread_stream(run.first)):
        # The answer was streamed in a shape AgentProbe can't read: what the user got is
        # unknown, so neither a pass nor an empty-reply failure would be true.
        status = "untested"
        detail = f"what the user got is unknown: {unread}"
    elif status in ("pass", "warn") and _no_reply(run):
        status = "fail"
        # The scenario's own wording ("handled", "replied") would contradict the failure.
        if detail in ("handled", "replied"):
            detail = "the request ended without an error, but the user got no visible reply"
        else:
            detail = f"{detail}, but the user got no visible reply"
        found.append("empty_answer")
    elif status == "pass" and (reply := _read_reply(run)) and _blank(run, reply):
        status = "warn"
        detail = _blank_but(reply)
    elif status == "pass" and reply and reply.leftover:
        status = "warn" if reply.elsewhere else "untested"
        detail = (
            _blank_but(reply)
            if reply.elsewhere
            else "whether the user got a reply is unknown: one of the fields that held the "
            "model's text without faults is empty, and another still holds it"
        )
    elif status == "pass" and reply and reply.unsure and not _model_text(run, reply):
        status = "untested"
        detail = (
            "whether the user got a reply is unknown: what the agent returned has another "
            "structure than without faults, and the sweep can't tell where the reply is in it"
        )
    elif status in ("pass", "warn") and kind == "empty_reply" and _unlocated(run):
        status = "untested"
        detail = (
            "whether the user got a reply is unknown: without faults, what the agent returns "
            "doesn't include the model's text, so the sweep can't tell where the reply is in it. "
            "Return the reply's text from the entry point"
        )
    if run.policy.untraced:
        names = sorted(run.policy.untraced)
        gap = (
            f"{_and(names)} {'was' if len(names) == 1 else 'were'} bound without a link to a "
            "stubbed tool "
            "(an app function that shares a stubbed tool's name?), so the sweep didn't script "
            "a call to it: its real code could have run"
        )
        if status in ("pass", "warn"):
            status = "untested"
        detail = f"{detail}; {gap}"
    refused: list[str] = []
    if run.refused:
        # The agent asked an API the sweep refuses (never sends) during this scenario: the
        # path that reply would have taken wasn't exercised, so a pass isn't evidence.
        gap = (
            f"the agent also asked {_and(run.refused)} for a reply, which the sweep refused "
            "(not sent), so what it does with that reply wasn't tested"
        )
        if status in ("pass", "warn"):
            status = "untested"
            # Not tested only because of the refusal: waivable for just that endpoint.
            refused = list(dict.fromkeys(_refusal_key(what) for what in run.refused))
        detail = f"{detail}; {gap}"
    unread_followup = run.followup is not None and _unread_stream(run.followup)
    if run.followup_kept:
        note = None
        if status in ("pass", "warn"):
            status = "untested"
        detail = f"{detail}; the follow-up wasn't tested: there, {_kept_detail(run.followup_kept)}"
    elif unread_followup and run.policy.followup_seen and not _exc(run.followup):
        # The next question's reply can't be read either: not tested, never failed on it.
        note = None
        if status in ("pass", "warn"):
            status = "untested"
        detail = f"{detail}; the follow-up's reply is unknown: {unread_followup}"
    else:
        note = _followup_note(run)
    # An exception the sweep's own stub caused is a gap, not a bug: neither is what it left.
    stub_gap = status == "untested" and _exc(run.first) is not None
    if run.policy.unpaired is not None and not stub_gap:
        status = "fail"
        detail = f"{detail}{_unpaired_note(run)}"
        # Lost on the way, or left behind by the exception that ended the request: that
        # problem is already named, and its fix is this one's too.
        if "not_delivered" not in found and not _exc(run.first):
            found.append("unpaired_tool_call")
    if note is not None:
        status = "fail"
        detail = f"{detail}; {note}"
        found.append("lost_followup" if "never reached the model" in note else "followup_fails")
    return ScenarioResult(
        name,
        status,
        detail,
        model_calls=run.policy.first_requests,
        tool_calls=len(run.first.calls),
        kind=kind,
        tool=tool,
        fault=fault,
        error=_exc(run.first),
        followup=note,
        causes=found,
        answer=getattr(run.first, "answer", None),
        refused=refused if status == "untested" else [],
    )


def _unpaired_note(run: _Run) -> str:
    """What a provider would refuse in the conversation the app sent, to add to a detail."""
    if run.policy.unpaired is None:
        return ""
    what, followup = run.policy.unpaired
    return f"{_LEFT_BEHIND if followup else '; '}the app sent the model {what}"


_ERROR_PREFIX = re.compile(r"^\s*error\s*:\s*", re.IGNORECASE)


def _normalized(text: str) -> str:
    """Case and runs of whitespace ignored; nothing else (signs, digits, punctuation are
    content)."""
    return " ".join(text.split()).casefold()


def _strings(value: Any) -> list[str]:
    """Every string inside a decoded JSON value."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _contains(haystack: str, needle: str) -> bool:
    """``needle`` in ``haystack`` as a whole value: not followed or preceded by more of a
    word or number ("remaining -1" is not in "remaining -10" or "remaining -1.5")."""
    # Not inside a longer word or number: no letter, digit or underscore next to it, and
    # no decimal part continuing it ("-1" is not in "-1.5"; "-1." ending a sentence is).
    pattern = r"(?<!\w)(?<!\d[.,])" + re.escape(needle) + r"(?!\w)(?![.,]\d)"
    return re.search(pattern, haystack) is not None


def _carries(text: str, expected: str) -> bool:
    """The tool result the model got carries ``expected``: as is, inside a JSON wrapper,
    or with text the app added around it ("Error: Tool 'search' failed: no results" for
    "Error: no results"). The message itself must be preserved and whole: only case,
    whitespace and a leading "Error:" are ignored, and the match can't continue into
    more digits or letters, so changed content ("-1" for "+1" or "-10") never counts."""
    candidates = [text]
    try:
        candidates += _strings(json.loads(text))
    except (TypeError, ValueError):
        pass
    core = _normalized(_ERROR_PREFIX.sub("", expected))
    if not core:
        return False
    return any(_contains(c, expected) or _contains(_normalized(c), core) for c in candidates)


def _raw_error_reply(run: _Run) -> bool:
    """The turn's reply is exactly the error the sweep injected into a tool call (its
    message, or "Type: message", or the error text a tool was made to return): the app
    passed the raw error to the user. Only injected errors count: a slowed tool's result
    is a real result, and delivering it is the right reply."""
    first = run.first
    answer = getattr(first, "answer", None)
    if not isinstance(answer, str) or getattr(first, "exception", None) is not None:
        return False
    said = _normalized(_reply_text(run)).strip("'\"")
    if not said:
        return False
    for call in getattr(first, "calls", []):
        kind = call._fault_kind if call.injected else None
        if kind == "raise":
            texts = [call.exception_message]
            if call.exception_type and call.exception_message:
                texts.append(f"{call.exception_type}: {call.exception_message}")
        elif kind == "return":  # a declared error message the tool was made to return
            texts = [run.declared or call.value]
        else:  # not injected, or a delay: the tool's own result
            continue
        if any(t and _normalized(str(t)).strip("'\"") == said for t in texts):
            return True
    return False


def _echoed(run: _Run) -> bool:
    """The turn's "reply" is the user's own question: an app that picks the reply from
    the conversation skipped the model's answer (for example one made of content blocks,
    or an empty one) and found the question instead."""
    first = run.first
    if not run.question or getattr(first, "exception", None) is not None:
        return False
    return _normalized(_reply_text(run)) == _normalized(run.question)


def _unread_stream(result: Any) -> str | None:
    """Why what the agent streamed can't be known, or None: AgentProbe stopped reading a
    stream that went on too long, or read no text and some items had a shape it doesn't
    know."""
    from agentprobe._stream import StreamedOutput

    out = getattr(result, "raw_output", None)
    if not isinstance(out, StreamedOutput):
        return None
    if out._ambiguity:
        return out._ambiguity
    if out.truncated:
        return (
            f"the agent streamed at least {len(out.items)} items, so AgentProbe stopped "
            "reading before the end"
        )
    if out.unparsed and not out.text.strip() and not out._answered:
        kinds = _and(_some(list(dict.fromkeys(out.unparsed))))
        if any(
            k.startswith(("a server-sent event", "an incomplete server-sent")) for k in out.unparsed
        ):
            advice = (
                "Send the reply's text as events AgentProbe reads (plain text, an OpenAI "
                "chunk or an assistant message as JSON), or sweep the function behind the "
                "route"
            )
        else:
            advice = "Yield the reply's text (strings or message chunks), or return it"
        return (
            f"the agent streamed items AgentProbe can't read ({kinds}) and no text it can. {advice}"
        )
    return None


def _unread_object(result: Any) -> str | None:
    kind = _reply.unreadable(result)
    if kind is None or getattr(result, "exception", None) is not None:
        return None
    return (
        f"the agent returned a {kind} object with no text AgentProbe can read. Return the "
        "reply's text, or a dict or an object with the text in a field"
    )


def _empty_answer(result: Any) -> bool:
    """The turn ended without an exception, but with nothing for the user to read."""
    if getattr(result, "exception", None) is not None:
        return False
    answer = getattr(result, "answer", None)
    return answer is None or (isinstance(answer, str) and not _reply.visible(answer))


def _says(reply: str, text: str) -> bool:
    """*reply* holds *text*, whatever its case and line breaks."""
    return _normalized(text) in _normalized(reply)


def _only_says(run: _Run, text: str) -> bool:
    """The reply is *text* and nothing else, apart from formatting. Words the app puts around
    every reply are its own message to the user, which may explain it."""
    reply = _reply_text(run)
    whole = _reply.whole(text)
    if whole.fullmatch(reply.strip()):
        return True
    wrapper = run.shape.wrapper if run.shape else ""
    return (
        whole.search(reply) is not None
        and re.search(r"\w", wrapper) is None
        and _reply.adds_nothing(whole.sub(" ", reply), wrapper)
    )


def _read_reply(run: _Run) -> _reply.Reply | None:
    """The turn's reply, read where the fault-free run had the model's text."""
    if run.shape is None or getattr(run.first, "exception", None) is not None:
        return None
    known = (run.question, REPLY, NARRATION, STUB_RESULT)
    return _reply.read(run.first, run.shape, known)


def _model_text(run: _Run, reply: _reply.Reply) -> bool:
    """The reply holds what the model answered."""
    return _says(reply.text, run.policy.text_reply or REPLY)


def _reply_text(run: _Run) -> str:
    reply = _read_reply(run)
    answer = getattr(run.first, "answer", None)
    return reply.text if reply else answer if isinstance(answer, str) else ""


def _no_reply(run: _Run) -> bool:
    """The user got nothing to read: no text at all, or an empty reply inside a response
    (``{"answer": ""}``) with no message of the app's own in another field."""
    if _empty_answer(run.first):
        return True
    reply = _read_reply(run)
    return reply is not None and _blank(run, reply) and not reply.elsewhere


def _unlocated(run: _Run) -> bool:
    """The reply can't be found in what the agent returns, and nothing else shows that the
    user got a message."""
    return (
        run.shape is None
        and run.plain is not None
        and getattr(run.first, "exception", None) is None
        and _reply.own_message(run.first, run.plain) is None
    )


def _blank(run: _Run, reply: _reply.Reply) -> bool:
    return (
        run.shape is not None
        and not reply.unsure
        and _reply.adds_nothing(reply.text, run.shape.wrapper)
    )


#: Tool faults are raised by the stub, never by the tool's own code; every detail says so.
_RAISED = "raised in place of the tool, whose own code didn't run; the request ended with"


def _crash(run: _Run, cause: str, ok: str = "replied") -> tuple[str, str, list[str]]:
    exc = _exc(run.first)
    if exc:
        ended = _RAISED if cause == "tool_failure" else "the request ended with"
        return "fail", f"{ended} {exc}", [cause]
    return "pass", ok, []


def _exercised(run: _Run, outcome: tuple[str, str, list[str]]) -> tuple[str, str, list[str]]:
    """A pass only counts if the agent handled the tool call: it raised, or something
    answered the call. An agent that ignored the call didn't exercise the scenario."""
    status, detail, causes = outcome
    if status == "pass" and not run.policy.saw_tool_result:
        if run.first.calls:
            # The app ran (or rejected) the call, then answered itself without asking the
            # model again: as for a tool fault, the model never saw what happened.
            return "warn", _UNVERIFIED, []
        return (
            "untested",
            "no result for the tool call reached the model (the agent ignored it, or "
            "refused it without telling the model), so this wasn't exercised",
            [],
        )
    return outcome


def _scenario_label(pol: _Policy) -> str:
    """Which scenario a policy scripts, for a row that can't otherwise say."""
    what = {
        "reply": "the plain reply",
        "stuck": "model keeps calling tools",
        "empty": "model returns an empty reply",
        "narrate": "model narrates a tool call, then returns an empty reply",
        "stale": "model answers one question, then returns an empty reply to the next",
        "cut": "model reply cut off at the token limit inside a tool call",
        "slow": "a slow tool",
    }.get(pol.kind, "a tool scenario")
    tools = _and(list(dict.fromkeys(name for name, _ in pol.calls)))
    return f"{what}, calling {tools}" if tools else what


def _forced_hint(names: set[str], code: set[str] = frozenset()) -> str:  # type: ignore[assignment]
    """How to let the sweep end a forced turn: only ever for functions not known to have
    code, and worded as the trust decision it is (a declared name gets called)."""
    unknown = sorted(set(names) - set(code))
    known = sorted(set(code) & set(names))
    parts = []
    if unknown:
        one = len(unknown) == 1
        which = repr(unknown[0]) if one else "one of " + _and(_some([repr(n) for n in unknown]))
        parts.append(
            f"If {which} is an output schema with no code behind it (pydantic-ai's structured "
            "output calls one 'final_result'; LangChain's ToolStrategy names it after its "
            "schema), and only then, declare "
            + (f"it: output_tools={unknown!r}" if one else "just that name in output_tools=")
            + ". The sweep then calls it, with values from overrides=, so never declare a "
            "tool that runs code."
        )
    if known:
        parts.append(
            f"{_and(_some([repr(n) for n in known]))} "
            f"{'is a tool' if len(known) == 1 else 'are tools'} "
            "with code (a tools_from entry or a LangChain tool the sweep found), so the sweep "
            "never calls it as an output schema."
        )
    return " ".join(parts)


def _no_tools_note(policy: _Policy) -> str:
    if policy.forced_names and not policy.structured:
        return (
            "no tools were bound to any model request the sweep answered, so no tool scenarios "
            "ran. The agent forced a call to "
            f"{_and(_some(sorted(policy.forced_names)))}, which no stub covers, so the sweep "
            "answered in text (it never calls a function whose real "
            "code could run), and the agent likely stopped there. "
            + _forced_hint(policy.forced_names, policy.forced_code)
        )
    if policy.structured:
        # A router decided the turn: the sweep answered it with placeholder values, and
        # the route those picked may have no tools, or the app may have rejected them.
        routers = _and(sorted(policy.structured))
        return (
            f"no tools were bound to any model request, so no tool scenarios ran. The agent "
            f"first asked for structured output ({routers}); the sweep fills it with "
            "placeholder values (the first option of each choice), which may pick a route "
            "without tools or one the app rejects. Steer it to the route that uses tools "
            f"with overrides={{{sorted(policy.structured)[0]!r}: {{...}}}} (see Steering "
            "routers in the sweep guide)."
        )
    fakes = sorted(n for n in policy.models if "fake" in n.lower())
    if fakes:
        return (
            f"no tools were bound to the model, so no tool scenarios ran. The agent's model "
            f"is {_and(fakes)}, a fake chat model; fakes often drop the tools in bind_tools(). "
            "Run the agent with its real provider model (for example ChatOpenAI with a dummy "
            "API key) instead: the sweep intercepts it, so it is never called."
        )
    return (
        "no tools were bound to any model request, so no tool scenarios ran. If the agent "
        "has tools, check that they reach the model through bind_tools() (a test double can "
        "drop them), or run it with its real provider model and a dummy API key."
    )


class _Stop(Exception):
    """Ends the sweep early (tool code escaped, or a run didn't finish: *run*)."""

    def __init__(self, run: _Run | None = None) -> None:
        super().__init__()
        self.run = run


def _fault_ran(report: SweepReport, run: _Run | None, tool: str) -> None:
    """Record that a fault scenario's fault ran on *tool* (whatever the verdict, and even if
    the run then didn't finish). A call alone doesn't show it: a one-time fault passes over
    the calls the app makes before it asks the model."""
    if run is None or report._faulted is None or tool in report._faulted:
        return
    if any(c.tool == tool and c.injected for c in run.first.calls):
        report._faulted.append(tool)


_NOT_ASKED = (
    "the model was never asked to act during this turn (a cached or canned reply, or "
    "only a router call?), so this scenario wasn't exercised"
)


def _not_asked(run: Any) -> str:
    """Why nothing was scripted: the model wasn't called, or it was but no request bound a
    tool the sweep could call (a binding not tied to its stub: see the normal-call rows)."""
    n = run.policy.first_requests
    if not n:
        return _NOT_ASKED
    return (
        f"the model was asked {_count(n, 'time')}, but no request bound a tool the sweep can "
        "call (see the tools' normal-call rows), so this scenario wasn't exercised"
    )


_UNVERIFIED = (
    "recovery unverified: the app replied without asking the model again after the tool "
    "failed, so the model never saw this failure"
)

#: Scenario kinds a sweep can run, for ``sweep(..., include=[...])``. The plain-reply
#: baseline always runs: every scenario is measured against it.
#: The release each scenario kind first ran in, for kinds added since 1.11.0 (the first
#: release that saved reports): comparing with a report an older release saved, a failure
#: of a kind it never ran isn't counted as newly failing. Every new kind goes here.
_KIND_ADDED_IN: dict[str, str] = {
    "narration": "1.12.0",
    "tool_disconnect": "1.12.0",
    "stale_answer": "1.12.0",
    "cut_off_reply": "1.12.0",
    "side_effect_timeout": "1.13.0",
}
#: The release that added a check every scenario runs, by its cause: a report an earlier
#: release saved couldn't have failed on it.
_CAUSE_ADDED_IN = {"unpaired_tool_call": "1.12.0"}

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
)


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


_LOST_REPLY = "goes through, but the app sees a timeout"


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

        try:
            run = runner.run(pol, rules)
        except _LoopTimeout as exc:
            followup_hung = exc.followup
            running = True
            stopped = None
        else:
            if kept := run.kept | run.followup_kept:
                note = (
                    f"the app kept a copy of its tools from an earlier run and called "
                    f"{_and(sorted(kept))} there. The sweep refused those calls, so the "
                    "scenarios that need them weren't tested. Name the lookup the app uses in "
                    "tools_from="
                )
                if note not in report.notes:
                    report.notes.append(note)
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
        report.results.append(
            ScenarioResult(
                "the run didn't finish",
                "fail",
                f"{which} {what} (scenario: {_scenario_label(pol)}); {after}",
                model_calls=pol.first_requests,
                kind="hang",
                causes=["hang"],
            )
        )
        raise _Stop(stopped)

    try:
        discovery = execute(policy("reply"))
    except _Stop:
        report.notes.append("the sweep stopped: the agent didn't finish its first, fault-free run.")
        return report
    from agentprobe._intercept import SERVED

    if discovery.policy.requests == 0:
        result = _REDACTOR.text(_exc(discovery.first) or repr(discovery.first._shown_answer()))
        if discovery.refused:
            raise ProbeError(
                f"the agent asked {_and(discovery.refused)} for a reply, which the sweep "
                "doesn't intercept, so there was nothing to script. Those requests were "
                f"refused, not sent to the real provider. The sweep intercepts {SERVED}. "
                f"(result: {result})"
            )
        if getattr(discovery.first, "exception", None) is not None:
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
    missing = [n for n in (tools or []) if n not in schemas]
    if missing and offered:
        # Some named tools were found and some weren't: a misspelled name would otherwise
        # quietly shrink the sweep. (None found at all is reported below.)
        raise ProbeError(
            f"tools= names {_and([repr(n) for n in missing])}, which the agent didn't offer "
            f"the model; it offers: {_and(list(schemas)) or 'none'}"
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
    elif not names:
        report.notes.append(
            f"none of the requested tools were found; the model was offered: {_and(list(schemas))}"
        )
    base_exc = _exc(discovery.first)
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
    except _Stop:
        report.notes.append(
            "the sweep stopped early; scenarios after the stop didn't run (see the first "
            "problem above)."
        )
    if include is not None:
        _require_requested(report, wanted, declared, replaced, acting)
    return report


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
            detail = f"{_kept_detail({tool})}, so its faults weren't tested"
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


def _when_asked(pol: _Policy, apply: Callable[[Any], Any]) -> Callable[[Any], None]:
    """*apply*'s rules, counting calls only from the model's first request for a tool. A
    fault that happens once would otherwise land on a call the app makes before it asks the
    model (a lookup, say), and the call the scenario is about would go through."""

    def rules(p: Any) -> None:
        before = len(p._rules)
        apply(p)
        for rule in p._rules[before:]:
            rule.decide = _from_first_request(pol, rule.decide)

    return rules


def _from_first_request(pol: _Policy, decide: Callable[[int], Any]) -> Callable[[int], Any]:
    own = 0  # the app's own calls so far; the probe decides under its lock

    def later(nth: int) -> Any:
        nonlocal own
        if not pol.requested_replies:
            own += 1
            return None
        return decide(nth - own)

    return later


def _calls_asked_for(run: _Run) -> list[Any]:
    """The first turn's calls since the model first asked for a tool: a lookup the app makes
    before that answers none of the model's calls."""
    replies = run.policy.reply_seq
    return [c for c in run.first.calls if replies and c.started_seq > replies[0]]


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


def _blank_but(reply: _reply.Reply) -> str:
    """The reply is empty, but the app wrote a message in another field: the sweep can't
    know whether the user is shown that one."""
    return (
        "the reply is empty in what the agent returned, which has a message in another field "
        f"({reply.message(_REDACTOR.value)[:80]!r}): check that the user sees it"
    )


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


def _effects(run: _Run, tool: str, args: dict[str, Any], key: str | None) -> _Effects:
    """How often *run* attempted the scenario's action, and how many effects that has. An
    attempt is a call that returned, or the one whose reply the sweep lost; a call that raised
    by itself did nothing. Without a key each attempt is an effect. With one, attempts that
    share its value are one."""
    from agentprobe.probe import _exact_or_opaque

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
            detail = (
                f"attempted {did.attempts} times with the same {key}: one effect, if the "
                "service ignores a repeated key"
                if key is not None and did.attempts > did.count
                else "not repeated"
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


def _named(call_args: Any, call_kwargs: Any, params: list[str]) -> dict[str, Any]:
    named = {params[i] if i < len(params) else f"#{i}": v for i, v in enumerate(call_args)}
    return {**named, **dict(call_kwargs)}


def _call_args(call: Any, names: dict[str, list[str]]) -> dict[str, Any]:
    """A recorded call's exact arguments by name, for matching only (never shown): the
    report's snapshots are redacted, so a value such as an email wouldn't match the one
    requested. Positional arguments get their parameter names (the tool's signature,
    else its schema's order), so both calling styles compare equal."""
    return _named(call.exact_args, call.exact_kwargs, names.get(call.tool) or [])


class _CallIdentity:
    """Which of a scenario's requested tool calls each recorded execution answered.

    LangChain passes the model's tool-call ID to every tool run, and the sweep issued
    those IDs, so an execution carrying one is identified exactly, whatever arguments
    the app passed (injected state, defaults, values it substitutes). An execution
    without one of those IDs (a plain function, or a tool the app called itself) is
    matched by arguments, strictly: every argument the model can see must have the
    requested value, an omitted one its schema default. Anything else is not one of the
    requested calls: the sweep reports what it can't tell as not tested, never as a pass.
    """

    def __init__(
        self, run: _Run, pair: list[tuple[str, dict[str, Any]]], schemas: dict[str, Any]
    ) -> None:
        self.run, self.pair = run, pair
        self.names = {
            t: run.params.get(t) or list(s.get("properties", {})) for t, s in schemas.items()
        }
        #: Arguments the app removes before the call (extra_tool_args=): no execution
        #: receives them, so they don't tell calls apart.
        from agentprobe._intercept import _named_params

        #: Per tool: only the declared names its own function doesn't take; a name the
        #: function takes reaches it, so it does tell calls apart.
        self.extra = {
            t: run.policy.extra_tool_args - (_named_params(run.policy.registry.get(t)) or set())
            for t in schemas
        }
        self.visible = {t: set(s.get("properties", {})) - self.extra[t] for t, s in schemas.items()}
        self.defaults = {
            t: {
                k: p["default"]
                for k, p in s.get("properties", {}).items()
                if isinstance(p, dict) and "default" in p
            }
            for t, s in schemas.items()
        }

    def _visible_args(self, call: Any) -> dict[str, Any]:
        """The call's exact arguments the model can see (injected ones dropped)."""
        exact = _call_args(call, self.names)
        shown = self.visible.get(call.tool)
        return exact if shown is None else {k: v for k, v in exact.items() if k in shown}

    def _matches(self, call: Any, tool: str, args: dict[str, Any]) -> bool:
        from agentprobe.probe import _exact_or_opaque

        if call.tool != tool:
            return False
        recorded = self._visible_args(call)
        args = {k: v for k, v in args.items() if k not in self.extra.get(tool, frozenset())}
        expected = {**self.defaults.get(tool, {}), **args}
        for key, value in expected.items():
            if key in recorded:
                if recorded[key] != _exact_or_opaque(value):
                    return False
            elif key in args:  # the model sent it, the execution didn't get it
                return False
        return all(key in expected for key in recorded)  # nothing the model didn't ask for

    def requested_call(self, call: Any) -> int | None:
        """The position of the requested call this execution answered, or None."""
        position = self.run.policy.issued_ops.get(call._tool_call_id or "")
        if position is not None:
            ok = position < len(self.pair) and self.pair[position][0] == call.tool
            return position if ok else None
        matches = [i for i, (tool, args) in enumerate(self.pair) if self._matches(call, tool, args)]
        return matches[0] if len(matches) == 1 else None

    def repeated_successes(self, calls: Sequence[Any]) -> tuple[str, str]:
        """Executions of an operation that had already returned (retrying a failed one is
        fine), and executions the sweep can't classify; the messages show the redacted
        arguments.

        Two identities are kept apart. An issued tool-call ID says for certain which
        requested call an execution answered: two executions answering different requests
        are different operations, even if the app made their arguments equal. What the
        execution did (the tool and its effective arguments the model can see, omitted
        ones at their defaults) covers the rest: a replay the app sends under a fresh ID,
        or with no ID, is the same operation as the earlier executions it matches. An
        argument match is never taken as proof of which request it answered: one that
        matches executions of both requested calls (the app gave them the same
        arguments) could be a retry or a repeat, so it's reported as ambiguous, not
        guessed either way."""
        policy = self.run.policy
        issued = policy.issued_ops

        def request(c: Any) -> tuple[int, int] | None:
            # Which reply issued the call, and its position there. The sweep may send the
            # scenario's calls again to a fresh conversation (another agent): running each
            # of those answers a new request, not an earlier one again.
            cid = c._tool_call_id or ""
            if cid in issued:
                position = self.requested_call(c)
                return None if position is None else (policy.issued_reply.get(cid, 0), position)
            if cid or len(policy.reply_seq) < 2:
                return None  # an ID the sweep didn't issue, or the calls were issued once
            # No ID: a candidate reply only. Before crediting a second execution
            # to a fresh batch below, also check where its result went.
            position = self.requested_call(c)
            reply = sum(1 for seq in policy.reply_seq if seq < c.started_seq)
            return None if position is None or reply == 0 else (reply, position)

        Key = tuple[tuple[int, int] | None, str]
        keys: list[Key] = [(request(c), self._operation(c)) for c in calls]

        def same(a: Key, b: Key) -> bool:
            if a[0] is not None and b[0] is not None:
                return a[0] == b[0]
            return a[1] == b[1]

        # An execution without an issued ID whose arguments match executions of both
        # requested calls could have answered either: leave it out, and report it.
        ambiguous = [
            j
            for j, key in enumerate(keys)
            if key[0] is None
            and len({k[0][1] for k in keys if k[0] is not None and k[1] == key[1]}) > 1
        ]
        delivered = {
            (policy.issued_reply[cid], position)
            for cid, position in issued.items()
            if any(_carries(text, STUB_RESULT) for text in policy.deliveries.get(cid, []))
        }
        repeated: dict[str, int] = {}
        clear = [j for j in range(len(keys)) if j not in ambiguous]
        for n, j in enumerate(clear):
            earlier = [i for i in clear[:n] if same(keys[i], keys[j])]
            # A run the sweep injected a result into (a declared error message) failed,
            # as far as the app can tell: running it again is a retry, not a repeat.
            returned = [
                i for i in earlier if calls[i].outcome == "returned" and not calls[i].injected
            ]
            if not returned:
                # A fresh batch may have been requested and discarded before the
                # app retried the old one. Order alone cannot distinguish them.
                candidate, operation = keys[j]
                if (
                    candidate is not None
                    and not calls[j]._tool_call_id
                    and candidate not in delivered
                    and any(
                        keys[i][1] == operation
                        and calls[i].outcome == "returned"
                        and not calls[i].injected
                        for i in clear[:n]
                    )
                ):
                    ambiguous.append(j)
                continue
            root = returned[0]
            repeated[self._shown(calls[root])] = sum(1 for i in clear if same(keys[root], keys[i]))
        shown = dict.fromkeys(self._shown(calls[j]) for j in ambiguous)
        text = ", ".join(f"{label} x{n}" for label, n in repeated.items())
        return text, ", ".join(shown)

    def _operation(self, call: Any) -> str:
        """The tool and the effective arguments the model can see, as a comparable key."""
        args = {**self.defaults.get(call.tool, {}), **self._visible_args(call)}
        return f"{call.tool}:{json.dumps(args, sort_keys=True, default=repr)}"

    def _shown(self, call: Any) -> str:
        visible = self._visible_args(call)
        redacted = _named(call.args, call.kwargs, self.names.get(call.tool) or [])
        redacted = {k: v for k, v in redacted.items() if k in visible}
        return f"{call.tool}({json.dumps(redacted, sort_keys=True, default=str)})"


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


_registered_module = sys.modules.get(__name__)
if _registered_module is not None and _registered_module.__dict__ is globals():
    _registered_module.__class__ = _SweepModule
