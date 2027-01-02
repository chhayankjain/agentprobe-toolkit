"""The result of a run: its evidence, the assertions on it and its report."""

from __future__ import annotations

import collections.abc
import dataclasses
import inspect
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentprobe._probe.answer import _answer_parts, _why_not_empty
from agentprobe._probe.checks import (
    _ambiguous_result_id,
    _call_args,
    _compile,
    _match_call,
    _matches_call_args,
)
from agentprobe._probe.gate import _gate, _scenario_problem
from agentprobe._probe.narrative import (
    _MODEL_FAULT_WORDS,
    _REJECTED_WORDS,
    _STATUS_WORDS,
    _and_list,
    _call_outcome,
    _capped,
    _times,
    _trace_ids,
)
from agentprobe._probe.records import AssertionRecord, CallRecord, GateReport, ScenarioEvidence
from agentprobe._probe.values import (
    _BINARY,
    _EXCEPTION_PREVIEW,
    _binary_summary,
    _exact_or_opaque,
    _find_opaque,
    _jsonable,
    _presentable,
    _short,
)
from agentprobe._redaction import Redactor
from agentprobe._stream import StreamedOutput
from agentprobe._text import exc_text as _exc_text
from agentprobe.errors import ProbeError
from agentprobe.scripted_model import ModelCallRecord, ScriptedModel

SCHEMA_VERSION = "1.7"


#: Answers and exception messages shown in summaries and assertion messages are
#: previews; ``to_dict()`` keeps the full (redacted) text.
_ANSWER_PREVIEW = 500


_MATCH_PREVIEW = 200


#: Backstop: no assertion name or message is stored or raised longer than this.
_MESSAGE_LIMIT = 2000


@dataclass
class ProbeResult:
    """Outcome of :meth:`Probe.run` / :meth:`Probe.arun`, in three separate parts.

    * **Observed:** ``calls`` (a snapshot at the end of the run, pending calls
      included), ``answer``, ``exception``, ``elapsed_ms``, ``deadline_exceeded``,
      ``still_running``, ``cancelled`` and ``scenarios`` (evidence).
    * **Asserted:** ``assertions``, filled by the ``assert_*`` methods.
    * **Inferred:** :attr:`retries` and :attr:`fallbacks`, heuristics over the
      call log, labelled as such.

    The snapshot never changes after the run returns, even if a still-running
    agent completes more calls later.
    """

    input: Any
    answer: str | None
    raw_output: Any
    exception: BaseException | None
    elapsed_ms: float
    deadline_seconds: float | None
    deadline_exceeded: bool
    still_running: bool
    calls: list[CallRecord]
    scenarios: list[ScenarioEvidence]
    known_tools: list[str]
    cancelled: bool = False  # cancellation confirmed (async agents only)
    cancel_requested: bool = False  # cancellation was requested at the deadline
    assertions: list[AssertionRecord] = field(default_factory=list)
    #: Requests to scripted models (``p.model(...)``), snapshot at the end of the run.
    model_calls: list[ModelCallRecord] = field(default_factory=list)
    #: Gate failures from scripted models: rejected requests and unused steps.
    model_problems: list[str] = field(default_factory=list)
    scripted_models: int = 0
    _model_owner: object = field(default=None, repr=False, compare=False)
    # When each of this run's model requests started and its response was returned.
    _timeline: dict[tuple[int, int], tuple[int, int | None]] = field(
        default_factory=dict, repr=False, compare=False
    )
    # Calls of computed steps that hadn't finished: (model, tool, call ID, start).
    _computing_calls: tuple[tuple[int, str, str | None, int], ...] = field(
        default=(), repr=False, compare=False
    )
    _redactor: Redactor = field(default_factory=Redactor, repr=False, compare=False)
    # Report-only registration metadata, including tools that were never called.
    # Exact assertion comparisons continue to use each call's own signature.
    _signatures: dict[str, inspect.Signature | None] = field(
        default_factory=dict, repr=False, compare=False
    )
    #: The answer as reports show it, taken when the run ended: the agent's output can
    #: be changed or reused afterwards, and a report must describe this run.
    _answer_shown: str | None = field(default=None, init=False, repr=False, compare=False)
    #: Why a blank answer isn't an empty one (see _why_not_empty), taken then too.
    _not_empty: tuple[str, str] | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._answer_shown = self._present_answer()
        if self.answer is not None and not self.answer.strip():
            self._not_empty = _why_not_empty(self.raw_output)

    def __repr__(self) -> str:
        # Metadata only: pytest prints this for every failing assert_* call, so the
        # input, answer, raw output and exception message stay out of it.
        answer = "None" if self.answer is None else f"<{len(self.answer)} chars>"
        failed = sum(1 for a in self.assertions if a.status != "pass")
        parts = [
            f"answer={answer}",
            f"exception={type(self.exception).__name__ if self.exception else None}",
            f"calls={len(self.calls)}",
            f"model_calls={len(self.model_calls)}",
            f"assertions={len(self.assertions)} ({failed} not passed)",
            f"elapsed_ms={self.elapsed_ms:.0f}",
        ]
        if self.still_running:
            parts.append("still_running=True")
        return f"ProbeResult({', '.join(parts)})"

    # ---- inferred (heuristics) ------------------------------------------------

    def _ordered_pairs(self) -> list[tuple[CallRecord, CallRecord]]:
        """Consecutive calls in invocation order where the first had already
        failed before the second started (concurrent calls are never paired)."""
        ordered = sorted(self.calls, key=lambda c: c.index)
        return [
            (prev, cur)
            for prev, cur in zip(ordered, ordered[1:])
            if prev.outcome == "raised"
            and prev.completed_seq is not None
            and prev.completed_seq < cur.started_seq
        ]

    @property
    def retries(self) -> dict[str, int]:
        """Heuristic: the same tool called next, after that tool had raised."""
        out: dict[str, int] = {}
        for prev, cur in self._ordered_pairs():
            if cur.tool == prev.tool:
                out[cur.tool] = out.get(cur.tool, 0) + 1
        return out

    @property
    def fallbacks(self) -> list[tuple[str, str]]:
        """Heuristic: ``(failed_tool, next_tool)`` when a different tool was called
        next, after a tool had raised."""
        return [(p.tool, c.tool) for p, c in self._ordered_pairs() if c.tool != p.tool]

    # ---- assertions -------------------------------------------------------------

    def _record(self, name: str, status: str, message: str, required: bool) -> None:
        __tracebackhide__ = True  # the assertion's own line is the useful frame
        name = self._redactor.preview(name, _MESSAGE_LIMIT)
        message = self._redactor.preview(message, _MESSAGE_LIMIT)
        self.assertions.append(AssertionRecord(name, status, message, required))
        if status != "pass" and required:
            raise AssertionError(f"{name}: {message}\n\n{self.summary()}")

    def _no_answer_reason(self, *, blank_ok: bool = False) -> tuple[str, str] | None:
        """Why an answer assertion cannot pass: (status, message), or None. A blank answer
        is a reason too, unless *blank_ok*."""
        if self.still_running:
            return (
                "unassessed",
                "the agent was still running at the deadline, so there is no final answer",
            )
        if self.cancelled:
            return ("unassessed", "the agent was cancelled at the deadline; no final answer")
        if isinstance(self.raw_output, StreamedOutput) and self.raw_output._ambiguity:
            return ("unassessed", self.raw_output._ambiguity)
        if isinstance(self.raw_output, StreamedOutput) and self.raw_output.truncated:
            return (
                "unassessed",
                f"the agent streamed at least {len(self.raw_output.items)} items, so AgentProbe "
                "stopped reading it before the end: the answer isn't known",
            )
        if self.exception is not None:
            return (
                "fail",
                f"no answer: the agent raised {self._exception_preview()}",
            )
        if self.answer is None:
            also = ", not an empty string" if blank_ok else ""
            return ("fail", f"no answer: the agent returned None{also}")
        if not blank_ok and not self.answer.strip():
            return (
                "fail",
                f"no answer: the agent returned a blank answer ({self._answer_preview()})",
            )
        return None

    def _exception_preview(self) -> str:
        assert self.exception is not None
        text = self._redactor.preview(_exc_text(self.exception), _EXCEPTION_PREVIEW)
        return f"{type(self.exception).__name__}: {text}"

    def _match_preview(self, match: re.Match[str]) -> str:
        text = match.group(0)
        shown = _short(text, _MATCH_PREVIEW, redactor=self._redactor)
        if len(text) > _MATCH_PREVIEW:
            shown += f" ({len(text)} chars at position {match.start()})"
        return shown

    def _shown_answer(self) -> str | None:
        """The answer as reports show it, as it was when the run ended."""
        return self._answer_shown

    def _present_answer(self) -> str | None:
        """The answer for reports. An answer made from binary data, the output
        itself or anything inside the value it came from, is that data's str(), kept
        for assertions; reports show the binary parts by type and size instead."""
        if not self._redactor.enabled or self.answer is None:
            return self.answer
        _, source, key = _answer_parts(self.raw_output)
        if key is not None and self._redactor.sensitive(key, self.answer):
            return self._redactor.marker(self.answer)
        if source is None or isinstance(source, str):
            return self.answer
        if isinstance(source, _BINARY):
            return _binary_summary(source)
        try:
            shown = str(_presentable(source, self._redactor))
        except Exception:  # noqa: BLE001 - an odd value: keep the answer as it was made
            return self.answer
        return shown if shown != self.answer else self.answer

    def _answer_preview(self) -> str:
        shown_answer = self._shown_answer()
        if shown_answer is not self.answer:  # binary parts masked: redact and shorten it too
            return self._redactor.preview(str(shown_answer), _ANSWER_PREVIEW)
        shown = _short(self.answer, _ANSWER_PREVIEW, redactor=self._redactor)
        if self.answer is not None and len(self.answer) > _ANSWER_PREVIEW:
            shown += f" ({len(self.answer)} chars; full text in to_dict())"
        return shown

    def assert_answer_contains(
        self, text: str, *, case_sensitive: bool = False, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and it contains *text*."""
        name = f"answer contains {text!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        hay, needle = (self.answer, text) if case_sensitive else (self.answer.lower(), text.lower())
        if needle in hay:
            self._record(name, "pass", "found", required)
        else:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        return self

    def assert_answer_not_contains(
        self, text: str, *, case_sensitive: bool = False, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and it does not contain *text*.

        A crash or a ``None`` answer does **not** pass: "no answer" is not the
        same as "an answer without the claim". Check crashes with
        :meth:`assert_no_crash`.
        """
        name = f"answer does not contain {text!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        hay, needle = (self.answer, text) if case_sensitive else (self.answer.lower(), text.lower())
        if needle in hay:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        else:
            self._record(name, "pass", "absent", required)
        return self

    def assert_answer_matches(
        self, pattern: str | re.Pattern[str], *, flags: int = 0, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and *pattern* matches somewhere in it.

        Uses :func:`re.search`. Matching is case-sensitive unless you pass
        ``flags=re.IGNORECASE`` (or write ``(?i)`` in the pattern). Useful when the
        wording varies between models or prompts:
        ``assert_answer_matches(r"could(n't| not) (confirm|verify)")``.
        """
        regex = _compile(pattern, flags)
        name = f"answer matches {regex.pattern!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        if (match := regex.search(self.answer)) is not None:
            self._record(name, "pass", f"matched {self._match_preview(match)}", required)
        else:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        return self

    def assert_answer_not_matches(
        self, pattern: str | re.Pattern[str], *, flags: int = 0, required: bool = True
    ) -> ProbeResult:
        """The agent produced a final answer, and *pattern* matches nowhere in it.

        Like :meth:`assert_answer_not_contains`, a crash or a ``None`` answer does
        **not** pass.
        """
        regex = _compile(pattern, flags)
        name = f"answer does not match {regex.pattern!r}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        if (match := regex.search(self.answer)) is not None:
            self._record(
                name,
                "fail",
                f"matched {self._match_preview(match)} in answer {self._answer_preview()}",
                required,
            )
        else:
            self._record(name, "pass", "no match", required)
        return self

    def assert_answer(
        self,
        check: Callable[[str], object],
        description: str | None = None,
        *,
        required: bool = True,
    ) -> ProbeResult:
        """The agent produced a final answer, and ``check(answer)`` is truthy.

        For checks that text matching can't express: parse a number, compare
        JSON, call a classifier. *description* names the check in reports
        (defaults to the function's name). If *check* raises, the assertion
        fails with that exception, never passes. *check* must be synchronous:
        if it returns an awaitable (an ``async def`` function, for example), the
        assertion fails instead of treating the unawaited coroutine as true.
        Likewise, if it returns an iterator (a generator function's result,
        ``map(...)``, ``iter(...)``), the assertion fails: iterator results
        aren't evaluated as predicates, and a generator's body hasn't run.
        """
        label = description or getattr(check, "__name__", None) or repr(check)
        name = f"answer satisfies {label}"
        if (reason := self._no_answer_reason()) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        error: str | None = None
        ok = False
        try:
            value = check(self.answer)
        except Exception as exc:  # noqa: BLE001 - reported as the assertion's failure
            error = f"the check raised {type(exc).__name__}: {_exc_text(exc)}"
        else:
            if inspect.isawaitable(value):
                # An async check returns a coroutine, which is always truthy; it
                # was never run, so it must not count as a pass.
                if inspect.iscoroutine(value):
                    value.close()  # never awaited: close it to avoid a warning
                error = (
                    "the check returned an awaitable, so it never ran; "
                    "pass a synchronous function (await your async check yourself)"
                )
            elif isinstance(value, (collections.abc.Iterator, collections.abc.AsyncIterator)):
                # A generator function (a ``yield`` anywhere in the check) returns
                # a generator without running its body, and a generator (like most
                # iterators) is truthy, so bool() would pass a check that never
                # ran. Iterator results aren't evaluated as predicates. Neither
                # consume nor close it: either could run arbitrary code (a started
                # generator's cleanup), and nothing may stop this failure being
                # recorded.
                error = (
                    f"the check returned an iterator ({type(value).__name__}); iterator "
                    "results aren't evaluated as predicates (a generator check's body "
                    "never runs); return True or False, for example with all(...)"
                )
            else:
                try:
                    ok = bool(value)
                except Exception as exc:  # noqa: BLE001 - e.g. a multi-element NumPy array
                    error = (
                        f"the check's result has no truth value "
                        f"({type(exc).__name__}: {_exc_text(exc)}); return True or False"
                    )
        if error is not None:
            self._record(name, "fail", error, required)
        elif ok:
            self._record(name, "pass", "check returned a truthy value", required)
        else:
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        return self

    def assert_answer_empty(self, *, strict: bool = False, required: bool = True) -> ProbeResult:
        """The agent finished and returned an empty answer.

        For an agent that is meant to say nothing in some case, so that its caller
        decides what to show. An answer of only whitespace counts as empty unless
        *strict*. ``None``, a crash and a run without a final answer do **not** pass,
        and neither does a last message with no text but something else in it, such
        as an image or a tool call. Every other answer assertion still fails on an
        empty answer.
        """
        name = "answer is exactly ''" if strict else "answer is empty"
        if (reason := self._no_answer_reason(blank_ok=True)) is not None:
            self._record(name, *reason, required)
            return self
        assert self.answer is not None
        if self.answer.strip():
            self._record(name, "fail", f"answer was {self._answer_preview()}", required)
        elif self._not_empty is not None:
            self._record(name, *self._not_empty, required)
        elif strict and self.answer:
            self._record(
                name, "fail", f"answer was only whitespace: {self._answer_preview()}", required
            )
        else:
            self._record(name, "pass", f"answer was {self._answer_preview()}", required)
        return self

    @property
    def _unread_rest(self) -> str | None:
        """Why what the agent did later is unknown: AgentProbe stopped reading its stream."""
        if isinstance(self.raw_output, StreamedOutput) and self.raw_output.truncated:
            return (
                f"the agent streamed at least {len(self.raw_output.items)} items, and AgentProbe "
                "stopped reading it before the end, so what happened after that isn't known"
            )
        return None

    def assert_no_crash(self, *, required: bool = True) -> ProbeResult:
        """No exception escaped the agent."""
        name = "no unhandled exception"
        if self.still_running or self.cancelled:
            self._record(name, "unassessed", "the agent did not finish", required)
        elif self.exception is not None:
            self._record(name, "fail", self._exception_preview(), required)
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", "none raised", required)
        return self

    def assert_within(self, seconds: float, *, required: bool = True) -> ProbeResult:
        """The run finished within *seconds*. A run that is still going or was
        cancelled fails here: exceeding the deadline is an observed fact."""
        name = f"finished within {seconds:g}s"
        took = f"took {self.elapsed_ms / 1000:.2f}s"
        if self.still_running:
            self._record(name, "fail", took + " and is still running", required)
        elif self.cancelled:
            self._record(name, "fail", took + " and was cancelled", required)
        elif self.elapsed_ms > seconds * 1000:
            self._record(name, "fail", took, required)
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", took, required)
        return self

    def _calls_to(self, tool: str) -> list[CallRecord]:
        return [c for c in self.calls if c.tool == tool and not c.after_probe_end]

    def assert_called(self, tool: str, *, required: bool = True) -> ProbeResult:
        """*tool* was called (a call in flight counts: the boundary was reached)."""
        name = f"tool {tool!r} was called"
        n = len(self._calls_to(tool))
        if n:
            self._record(name, "pass", f"{n} call(s)", required)
        elif self.still_running:
            self._record(
                name, "unassessed", "not yet called, and the agent is still running", required
            )
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "fail", "0 calls", required)
        return self

    def assert_not_called(self, tool: str, *, required: bool = True) -> ProbeResult:
        """*tool* was never called. A call in flight is a call. While the agent is
        still running, "not called yet" cannot establish "never called"."""
        name = f"tool {tool!r} was not called"
        calls = self._calls_to(tool)
        if calls:
            pending = sum(1 for c in calls if c.status == "pending")
            detail = f"{len(calls)} call(s)" + (f", {pending} still in flight" if pending else "")
            self._record(name, "fail", detail, required)
        elif self.still_running:
            self._record(
                name, "unassessed", "not called yet, but the agent is still running", required
            )
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", "0 calls", required)
        return self

    def _record_call_check(
        self, name: str, status: str, message: str, calls: list[CallRecord], required: bool
    ) -> ProbeResult:
        if status == "unassessed":
            message += ", and the agent is still running"
        if status != "pass":
            recent = ", ".join(f"#{c.index} {c.tool}({_call_args(c)})" for c in calls[-5:])
            message += f". Recent calls: {recent or 'none'}"
        self._record(name, status, message, required)
        return self

    def assert_called_with(self, tool: str, /, *args: Any, **kwargs: Any) -> ProbeResult:
        """Some call to *tool* had these arguments.

        Unlike ``unittest.mock``'s ``assert_called_with``, any call can match (not
        only the last), and arguments you leave out aren't checked. When the tool's
        signature is known, positional and keyword forms of an argument match each
        other; extra positional arguments (``*args``) must match exactly. Values are
        compared exactly, with Python's ``==`` on copies taken when the call
        started. An argument that couldn't be copied exactly (an arbitrary object)
        leaves the assertion ``unassessed``, never passed.

        All keywords describe the tool call, including keywords named ``tool`` or
        ``required``. The assertion is required.
        """
        expected_args = tuple(_exact_or_opaque(v) for v in args)
        expected_kwargs = {k: _exact_or_opaque(v) for k, v in kwargs.items()}
        for v in (*expected_args, *expected_kwargs.values()):
            if (opaque := _find_opaque(v)) is not None:
                raise ProbeError(
                    f"assert_called_with can't compare {opaque.type_name} exactly; expected "
                    "values must be built-in: None, bool, numbers, str, bytes, dates and "
                    "times, Decimal, UUID, paths, enum members, or list/tuple/dict/set of "
                    "these. Check other objects on result.calls[i].raw_args yourself"
                )
        calls = self._calls_to(tool)
        shown_args = _jsonable(list(args), redactor=self._redactor)
        signatures = [self._signatures.get(tool), *(call.signature for call in calls)]
        for signature in signatures:
            if signature is not None:
                names = [
                    p.name
                    for p in signature.parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                ]
                for i, key in enumerate(names[: len(shown_args)]):
                    if self._redactor.sensitive(key, args[i]):
                        shown_args[i] = self._redactor.marker(args[i])
        name = (
            f"tool {tool!r} called with args={_short(shown_args)}, "
            f"kwargs={_short(_jsonable(kwargs, redactor=self._redactor))}"
        )
        undecided: list[CallRecord] = []
        for call in calls:
            verdict = _match_call(call, expected_args, expected_kwargs)
            if verdict:
                self._record(name, "pass", f"matched call #{call.index}", True)
                return self
            if verdict is None:
                undecided.append(call)
        if undecided:
            ids = ", ".join(f"#{c.index}" for c in undecided)
            message = f"call(s) {ids} had arguments that can't be compared exactly"
            self._record(name, "unassessed", message, True)
            return self
        status = "unassessed" if self.still_running else "fail"
        return self._record_call_check(name, status, "no matching invocation", calls, True)

    def assert_call_order(self, tools: Sequence[str], *, required: bool = True) -> ProbeResult:
        """Each tool was invoked after the preceding one, with other calls allowed between."""
        if isinstance(tools, (str, bytes)) or not isinstance(tools, Sequence):
            raise ProbeError("call order must be a sequence of tool names")
        if not all(isinstance(tool, str) for tool in tools):
            raise ProbeError("call order must contain only tool names")
        if not tools:
            raise ProbeError(
                "call order needs at least one tool name; an empty order checks nothing"
            )
        name = f"tool call order {list(tools)!r}"
        selected = set(tools)
        calls = sorted(
            (c for c in self.calls if not c.after_probe_end and c.tool in selected),
            key=lambda c: c.index,
        )
        remaining = iter(calls)
        for position, tool in enumerate(tools, start=1):
            if not any(c.tool == tool for c in remaining):
                status = "unassessed" if self.still_running else "fail"
                message = f"did not observe {tool!r} at position {position} in the expected order"
                return self._record_call_check(name, status, message, calls, required)
        self._record(name, "pass", "observed in invocation order", required)
        return self

    def assert_called_times(self, tool: str, n: int, *, required: bool = True) -> ProbeResult:
        """Exactly *n* invocations of *tool* started."""
        return self._assert_call_count(tool, n, at_most=False, required=required)

    def assert_called_at_most(self, tool: str, n: int, *, required: bool = True) -> ProbeResult:
        """At most *n* invocations of *tool* started."""
        return self._assert_call_count(tool, n, at_most=True, required=required)

    def _assert_call_count(
        self, tool: str, n: int, *, at_most: bool, required: bool
    ) -> ProbeResult:
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ProbeError(f"call count must be a non-negative integer, got {n!r}")
        name = f"tool {tool!r} called {'at most' if at_most else 'exactly'} {n} time(s)"
        calls = self._calls_to(tool)
        count = len(calls)
        if count > n:
            status = "fail"
        elif self.still_running:
            status = "unassessed"
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
            return self
        elif at_most or count == n:
            status = "pass"
        else:
            status = "fail"
        return self._record_call_check(name, status, f"observed {count} call(s)", calls, required)

    # ---- scripted-model assertions -----------------------------------------------

    def _model_requests(self) -> list[ModelCallRecord]:
        if self.scripted_models == 0:
            raise ProbeError(
                "this assertion needs a scripted model: create one with p.model(...) "
                "and give it to your agent"
            )
        return [r for r in self.model_calls if not r.after_probe_end]

    def assert_model_calls_at_most(self, n: int, *, required: bool = True) -> ProbeResult:
        """At most *n* requests reached the scripted model(s), rejected ones included."""
        if isinstance(n, bool) or not isinstance(n, int) or n < 0:
            raise ProbeError(f"model call count must be a non-negative integer, got {n!r}")
        requests = self._model_requests()
        served = sum(1 for r in requests if r.outcome == "served")
        name = f"model called at most {n} time(s)"
        message = f"{len(requests)} request(s), {served} served"
        if len(requests) > n:
            self._record(name, "fail", message, required)
        elif self.still_running:
            self._record(name, "unassessed", f"{message}; the agent was still running", required)
        elif self._unread_rest:
            self._record(name, "unassessed", self._unread_rest, required)
        else:
            self._record(name, "pass", message, required)
        return self

    def _ended_before_next_request(self, requests: list[ModelCallRecord]) -> str | None:
        """Why later evidence can't exist: the run ended right after a response
        that asked the agent to run tools. None if a later request was possible
        to observe and didn't happen for another reason."""
        if self.still_running or self.cancelled:
            return "the agent was still running, so later model requests can't be ruled out"
        if not requests:
            return "the scripted model was never called"
        last = requests[-1]
        if last.outcome == "served" and last.returned_tool_calls:
            return (
                f"the run ended right after model request {last.index} returned tool "
                "call(s); no later request reached the model, so its tool results were "
                "never observable"
            )
        return None

    def _has_matching_computing_call(
        self,
        tool: str | None,
        call_id: str | None,
        model: int | None,
        selected: ModelCallRecord | None,
    ) -> bool:
        """Whether an unfinished computed step could match the call selector, and, for the
        occurrence issued by *selected*, started early enough to come before it."""
        ticks = None if selected is None else self._timeline.get((selected.model, selected.index))
        return any(
            (model is None or m_id == model)
            and (cid == call_id if call_id is not None else name == tool)
            and (ticks is None or started < ticks[0])
            for m_id, name, cid, started in self._computing_calls
        )

    def _select_scripted_call(
        self,
        requests: list[ModelCallRecord],
        name: str,
        tool: str | None,
        args: dict[str, Any] | None,
        call_id: str | None,
        occurrence: int | None,
        required: bool,
        *,
        model: int | None = None,
    ) -> tuple[str, ModelCallRecord, str] | None:
        """Find the issuing request and call ID or record why selection failed."""
        if call_id is not None:
            if tool is not None or args is not None or occurrence is not None:
                raise ProbeError("pass call_id alone or a tool name and args")
            name += f"call ID {call_id!r}"
        else:
            if tool is None:
                raise ProbeError("pass a tool name or call_id")
            name += tool
            if args is not None:
                name += " with the given arguments"
        if occurrence is not None:
            if isinstance(occurrence, bool) or not isinstance(occurrence, int) or occurrence < 1:
                raise ProbeError("occurrence must be a positive integer")
            name += f" (occurrence {occurrence})"

        matches = [
            (r, c["id"])
            for r in requests
            if r.outcome == "served"
            for c in r.returned_tool_calls
            if (
                c["id"] == call_id
                if call_id is not None
                else c["name"] == tool and (args is None or _matches_call_args(c, args))
            )
        ]
        interrupted = self.still_running or self.cancelled or self.cancel_requested
        if not matches or (occurrence is not None and occurrence > len(matches)):
            status = "unassessed" if interrupted else "fail"
            reason = (
                "no matching scripted tool call"
                if occurrence is None
                else f"observed {len(matches)} matching call(s)"
            )
            self._record(name, status, reason, required)
            return None
        if occurrence is None and len(matches) > 1:
            ids = ", ".join(f"{cid} (model {r.model}, request {r.index})" for r, cid in matches)
            self._record(name, "fail", f"ambiguous call: {ids}", required)
            return None
        if occurrence is not None:
            # Reports group by model. A stable sort keeps parallel calls in reply order.
            matches.sort(key=lambda pair: pair[0].run_index or 0)
        issued, cid = matches[(occurrence or 1) - 1]
        if interrupted and self._has_matching_computing_call(
            tool, call_id, model, None if occurrence is None else issued
        ):
            self._record(
                name,
                "unassessed",
                "a matching computed step was still running when the run was interrupted",
                required,
            )
            return None
        return name, issued, cid

    def assert_model_received(
        self,
        pattern: str | re.Pattern[str],
        *,
        role: str | None = None,
        request: int | None = None,
        model: ScriptedModel | int | None = None,
        before_call: str | None = None,
        args: dict[str, Any] | None = None,
        call_id: str | None = None,
        occurrence: int | None = None,
        required: bool = True,
    ) -> ProbeResult:
        """Some message sent to the scripted model matches *pattern* (a
        case-insensitive substring, or a compiled regex). ``role`` limits the search
        to ``"user"``, ``"assistant"``, ``"tool"`` or ``"system"`` messages.

        ``request=N`` selects the Nth request started in this run (1-based).
        ``model`` limits the search and numbering to one scripted model or its
        1-based report number. Use ``before_call`` with a tool name and optional
        exact ``args``, or ``call_id`` alone, to check the request that issued a call.
        ``occurrence=N`` selects the Nth call matching the name and, if supplied,
        the exact ``args`` (1-based).

        Unassessed (not passed) when the run ended before the model could have
        received it; fails when later requests happened without it."""
        requests = self._model_requests()
        shown = pattern.pattern if isinstance(pattern, re.Pattern) else pattern
        name = f"model received {shown!r}" + (f" in a {role} message" if role else "")
        if model is not None:
            if isinstance(model, ScriptedModel):
                if model._order.owner is not self._model_owner:
                    raise ProbeError("unknown scripted model for this run")
                model = model._id
            if (
                isinstance(model, bool)
                or not isinstance(model, int)
                or not 1 <= model <= self.scripted_models
            ):
                raise ProbeError("unknown scripted model for this run")
            requests = [r for r in requests if r.model == model]
            name += f" on model {model}"
        by_call = any(x is not None for x in (before_call, args, call_id, occurrence))
        if by_call:
            if request is not None:
                raise ProbeError("pass request or a call selector, not both")
            selected = self._select_scripted_call(
                requests,
                name + " before ",
                before_call,
                args,
                call_id,
                occurrence,
                required,
                model=model,
            )
            if selected is None:
                return self
            name, issued, cid = selected
            requests = [issued]
        elif request is not None:
            if isinstance(request, bool) or not isinstance(request, int) or request < 1:
                raise ProbeError("request must be a positive integer")
            name += f" in request {request}"
            if request > len(requests):
                interrupted = self.still_running or self.cancelled or self.cancel_requested
                status = "unassessed" if interrupted else "fail"
                self._record(name, status, f"observed {len(requests)} model request(s)", required)
                return self
            # Reports group by model. Only a single model's records are already
            # in start order, and its index can span several runs.
            if model is None:
                requests.sort(key=lambda r: r.run_index or 0)
            requests = [requests[request - 1]]
        for position, r in enumerate(requests, start=request or 1):
            for m in r.messages:
                if role is not None and m["role"] != role:
                    continue
                text = m["content"] or ""
                hit = (
                    pattern.search(text) is not None
                    if isinstance(pattern, re.Pattern)
                    else pattern.lower() in text.lower()
                )
                if hit:
                    if by_call:
                        where = f"run request {r.run_index} (call {cid})"
                    elif model is not None:
                        where = f"model {model} request {position} (run request {r.run_index})"
                    elif request is not None:
                        where = f"run request {r.run_index}"
                    else:
                        where = f"model request {r.index}"
                    self._record(name, "pass", f"in {where} ({m['role']})", required)
                    return self
        if request is not None or by_call:
            self._record(name, "fail", "not in the selected request", required)
            return self
        why = self._ended_before_next_request(requests)
        if why is not None:
            self._record(name, "unassessed", why, required)
        else:
            self._record(name, "fail", f"not in any of {len(requests)} model request(s)", required)
        return self

    def assert_tool_result_delivered(
        self,
        tool: str | None = None,
        *,
        args: dict[str, Any] | None = None,
        call_id: str | None = None,
        occurrence: int | None = None,
        contains: str,
        required: bool = True,
    ) -> ProbeResult:
        """Check the tool result in the issuing model's very next request.

        Select a single scripted call by ID or by tool name and exact arguments.
        Use ``occurrence=N`` for the Nth name and arguments match (1-based).
        Require exactly one result for that ID and a non-empty, case-insensitive substring.
        Delivery is unassessed if there is no next request or another model
        returned the same call ID before that request in the current run.
        Use distinct IDs across runs when retaining message history.
        """
        if not contains:
            raise ProbeError("contains must be a non-empty string")
        if call_id is None and (tool is None or args is None):
            raise ProbeError("pass call_id or both a tool name and args")

        requests = self._model_requests()
        selected = self._select_scripted_call(
            requests, "tool result delivered for ", tool, args, call_id, occurrence, required
        )
        if selected is None:
            return self
        name, issued, cid = selected
        label = f"{cid} (model {issued.model}, request {issued.index})"
        following = next(
            (r for r in requests if r.model == issued.model and r.index == issued.index + 1), None
        )
        if following is None:
            self._record(name, "unassessed", f"{label}: no next model request", required)
            return self
        if _ambiguous_result_id(requests, issued, following, cid, self._timeline):
            self._record(
                name,
                "unassessed",
                f"ambiguous result for {label}: ID reused across models",
                required,
            )
            return self
        results = [
            m["content"]
            for m in following.messages
            if m["role"] == "tool" and m["tool_call_id"] == cid
        ]
        where = f"in request {following.index}"
        if not results:
            self._record(name, "fail", f"{label}: missing tool result {where}", required)
        elif len(results) > 1:
            self._record(name, "fail", f"{label}: {len(results)} tool results {where}", required)
        elif contains.lower() not in results[0].lower():
            self._record(
                name, "fail", f"{label}: result {where} did not contain {contains!r}", required
            )
        else:
            self._record(name, "pass", f"{label}: delivered {where}", required)
        return self

    def assert_every_tool_call_answered(self, *, required: bool = True) -> ProbeResult:
        """Every tool call the scripted model returned came back to the model as a
        ``tool`` message with the same tool-call ID, in a later request.

        The model only sees tool results when the agent makes its next request, so
        a call with no later request is unassessed, not passed. On a follow-up turn, the
        tool calls the thread brings from earlier turns are checked too: the requests this
        run sent carry them, so each must carry its tool result as well. This checks
        tool-call completion only, not whether the task was done correctly."""
        requests = self._model_requests()
        name = "every tool call answered"
        issued = [
            (r, c["id"]) for r in requests if r.outcome == "served" for c in r.returned_tool_calls
        ]
        carried = self._carried_tool_calls(requests, {cid for _, cid in issued})
        if not issued and not carried:
            why = self._ended_before_next_request(requests) or "no tool calls were returned"
            self._record(name, "unassessed", f"nothing to check: {why}", required)
            return self
        missing: list[str] = []
        unobservable: list[str] = []
        for (model, cid), sent in carried.items():
            if not any(
                m["role"] == "tool" and m["tool_call_id"] == cid for x in sent for m in x.messages
            ):
                missing.append(
                    f"{cid} (from an earlier turn, in the thread sent in request {sent[0].index})"
                )
        for r, cid in issued:
            later = [x for x in requests if x.model == r.model and x.index > r.index]
            answered = any(
                m["role"] == "tool" and m["tool_call_id"] == cid for x in later for m in x.messages
            )
            if answered:
                continue
            (missing if later else unobservable).append(f"{cid} (request {r.index})")
        if missing:
            self._record(
                name,
                "fail",
                "later model requests never included a tool result for: " + ", ".join(missing),
                required,
            )
        elif unobservable or self.still_running or self.cancelled:
            why = self._ended_before_next_request(requests) or "the run ended"
            ids = ", ".join(unobservable) if unobservable else "later calls"
            self._record(name, "unassessed", f"{ids}: {why}", required)
        else:
            self._record(
                name, "pass", f"{len(issued) + len(carried)} tool call(s) answered", required
            )
        return self

    @staticmethod
    def _carried_tool_calls(
        requests: list[ModelCallRecord], issued: set[str]
    ) -> dict[tuple[int, str], list[ModelCallRecord]]:
        """Tool calls from earlier turns that this run's requests carry in their history
        (an assistant message's tool-call IDs that no request of this run returned),
        with the requests that carried each one, in order."""
        carried: dict[tuple[int, str], list[ModelCallRecord]] = {}
        for x in requests:
            for m in x.messages:
                if m["role"] != "assistant":
                    continue
                for cid in m.get("tool_call_ids") or ():
                    if cid not in issued:
                        sent = carried.setdefault((x.model, cid), [])
                        if not sent or sent[-1] is not x:
                            sent.append(x)
        return carried

    def assert_scenarios_exercised(self) -> ProbeResult:
        """Every required scenario fired (also enforced when the probe closes)."""
        missing = [s for s in self.scenarios if s.required and s.status != "exercised"]
        if missing:
            self._record(
                "required scenarios exercised",
                "fail",
                "; ".join(_scenario_problem(s, self.known_tools, self.calls) for s in missing),
                True,
            )
        else:
            self._record("required scenarios exercised", "pass", "all fired", True)
        return self

    # ---- gate --------------------------------------------------------------------

    def gate(self) -> GateReport:
        """Pass only if every required scenario was exercised and every required
        assertion passed. Unassessed, error and missing evidence never pass."""
        report = _gate(
            self.scenarios, self.assertions, self.known_tools, self.calls, self.model_problems
        )

        report.failures = [self._redactor.text(f) for f in report.failures]
        return report

    # ---- presentation ----------------------------------------------------------

    def narrative(self) -> str:
        """What happened, in a few plain sentences built from the call log (never from a
        model): what each tool did, in order, what the scripted model was asked and
        what was injected there, how the run ended, scenarios that never fired, and
        the checks that didn't pass. Retries and fallbacks are heuristics over the call
        log and are labelled as inferred. Redacted like the rest of the report.
        ``summary()`` starts with it."""
        out: list[str] = []
        calls = sorted(self.calls, key=lambda c: c.index)
        # Runs of calls to one tool with the same outcome, in start order. A call that
        # started before the previous one finished overlapped it: those are joined with
        # "at the same time", never "then" (as retries and fallbacks never pair them).
        groups: list[dict[str, Any]] = []
        for c in calls:
            what = _call_outcome(c)
            last = groups[-1]["last"] if groups else None
            overlaps = last is not None and (
                last.completed_seq is None or last.completed_seq > c.started_seq
            )
            if groups and groups[-1]["tool"] == c.tool and groups[-1]["what"] == what:
                group = groups[-1]
                group["times"] += 1
                group["overlapped"] = group["overlapped"] or overlaps
                group["last"] = c
            else:
                groups.append(
                    {
                        "tool": c.tool,
                        "what": what,
                        "times": 1,
                        "overlapped": False,
                        "last": c,
                        "joins_at_once": overlaps,
                    }
                )
        if groups:
            text = ""
            for i, group in enumerate(groups):
                did, note = group["what"]
                n = group["times"]
                times = (
                    "" if n == 1 else f" {n} times" + ("" if group["overlapped"] else " in a row")
                )
                if i:
                    text += " and, at the same time, " if group["joins_at_once"] else ", then "
                text += f"{group['tool']} {did}{times}" + (f" ({note})" if note else "")
            out.append(text + ".")  # tool names stay as written
        else:
            out.append("The agent called no tools.")
        # Retries and fallbacks are read off the order of calls, not observed: say so.
        if self.retries:
            retried = _and_list([f"{t} {_times(n)}" for t, n in self.retries.items()])
            out.append(f"Inferred from the call log: the agent retried {retried}.")
        for broken, next_tool in dict.fromkeys(self.fallbacks):
            out.append(
                f"Inferred from the call log: after {broken} failed, "
                f"the agent fell back to {next_tool}."
            )
        if self.model_calls:
            out.append(self._model_sentence())
        out.append(self._ending_sentence(bool(calls)))
        # Gate failures that aren't checks or scenarios: unusable evidence, unused steps.
        for tool in dict.fromkeys(c.tool for c in calls if c.unsupported):
            out.append(
                f"A call to {tool} can't count as evidence: it returned a lazy iterator "
                "(a generator, map(), a file, ...)."
            )
        unused = [p for p in self.model_problems if " unused: " in p or " delivered " in p]
        if unused:
            steps = "step was" if len(unused) == 1 else "steps were"
            out.append(f"{len(unused)} scripted model {steps} never fully used.")
        for scenario in self.scenarios:
            if scenario.required and scenario.status != "exercised":
                fired = "never fired" if scenario.injected == 0 else "only partly fired"
                out.append(
                    f'The scenario "{scenario.description}" {fired} '
                    f"({scenario.tool_calls} call(s) to {scenario.tool}"
                    + "".join(f"; {reason}" for reason in scenario.not_injected)
                    + ")."
                )
        # Assertion names state the expectation ("answer does not contain 'x'"), so
        # they are quoted as the check's name, never run into a sentence as a claim.
        by_status: dict[str, dict[str, None]] = {}  # a check run twice is named once
        for a in self.assertions:
            if a.required and a.status != "pass":
                by_status.setdefault(a.status, {})[f'"{a.name}"'] = None
        for status, found in by_status.items():
            names = list(found)
            noun = "The check" if len(names) == 1 else "The checks"
            verb = _STATUS_WORDS.get(status, f"ended as {status}")
            out.append(f"{noun} {_and_list(names)} {verb}.")
        return _capped(self._redactor.text("\n".join(out)))

    def _model_sentence(self) -> str:
        """How often the scripted model was asked, and which requests got an injected
        fault or were rejected, grouped by kind in the order they first happened."""
        counts: dict[tuple[str, str], int] = {}
        for r in self.model_calls:
            if r.outcome == "served":
                continue
            key = ("fault", r.fault or "") if r.outcome == "injected" else ("rejected", r.outcome)
            counts[key] = counts.get(key, 0) + 1
        phrases = []
        for i, ((kind, what), n) in enumerate(counts.items()):
            if kind == "fault":
                one, many = _MODEL_FAULT_WORDS.get(what, (f"got a {what}", f"got a {what}"))
                did = f"{one if n == 1 else many} (injected)"
            else:
                why = _REJECTED_WORDS.get(what, what)
                did = f"{'was' if n == 1 else 'were'} rejected ({why})"
            phrases.append(f"{n} of those requests {did}" if i == 0 else f"{n} {did}")
        models = sorted({r.model for r in self.model_calls})
        if len(models) == 1:
            text = f"The model was asked {_times(len(self.model_calls))}"
        else:
            each = ", ".join(
                f"model {m}: {sum(1 for r in self.model_calls if r.model == m)}" for m in models
            )
            text = (
                f"The {len(models)} scripted models were asked "
                f"{len(self.model_calls)} times in all ({each})"
            )
        return text + (f"; {_and_list(phrases)}." if phrases else ".")

    def _ending_sentence(self, called_tools: bool) -> str:
        """How the run ended: still running, cancelled, raised, or the answer."""
        deadline = (
            "its deadline"
            if self.deadline_seconds is None
            else f"its {self.deadline_seconds:g}s deadline"
        )
        if self.still_running:
            requested = ", even after cancellation was requested" if self.cancel_requested else ""
            return f"The agent was still running at {deadline}{requested}, so there is no answer."
        if self.cancelled:
            if self.deadline_exceeded:
                return f"The agent was cancelled at {deadline}, so there is no answer."
            return "The agent's run was cancelled before it finished, so there is no answer."
        if self.exception is not None:
            return f"The run ended with {self._exception_preview()}."
        shown = self._shown_answer()
        if shown is None:
            return "The agent returned no answer."
        then = "Then the agent" if called_tools else "The agent"
        if self._redactor.enabled and isinstance(self.raw_output, _BINARY):
            return f"{then} answered with binary data: {shown}"  # type and size, unquoted
        return f"{then} answered: {_short(shown, _MATCH_PREVIEW, redactor=self._redactor)}"

    def summary(self) -> str:
        lines = ["What happened", *("  " + ln for ln in self.narrative().splitlines()), "Observed"]
        if self.exception is not None:
            lines.append(f"  agent raised {self._exception_preview()}")
        lines.append(f"  final answer: {self._answer_preview()}")
        timing = f"  elapsed: {self.elapsed_ms / 1000:.2f}s"
        if self.deadline_exceeded:
            timing += f" (deadline {self.deadline_seconds:g}s exceeded"
            if self.still_running:
                timing += ", agent still running"
                if self.cancel_requested:
                    timing += " after cancellation was requested"
            elif self.cancelled:
                timing += ", agent cancelled"
            timing += ")"
        lines.append(timing)
        if not self.calls:
            lines.append("  tool calls: none")
        for c in sorted(self.calls, key=lambda c: c.index):
            if c.status == "pending":
                what = "IN FLIGHT (no result yet)"
            elif c.outcome == "returned":
                what = f"returned {c.value}"
            else:
                what = f"raised {c.exception_type}: {c.exception_message}"
            fault = f"  [injected: {c.fault}]" if c.injected else ""
            if c.original_value is not None:
                fault += f"  [the tool returned {c.original_value}]"
            if c.unsupported:
                fault += "  [UNSUPPORTED: not evidence, see gate]"
            lines.append(f"  {c.index}. {c.tool}({_call_args(c)}) {what}{fault}{_trace_ids(c)}")
        lines.append("  scenarios:")
        for s in self.scenarios:
            req = "required" if s.required else "optional"
            planned = "open-ended" if s.planned is None else str(s.planned)
            lines.append(
                f"    [{s.status}] {s.description} ({req}; injected {s.injected}/{planned}, "
                f"{s.tool_calls} call(s) to {s.tool}"
                + "".join(f"; {reason}" for reason in s.not_injected)
                + ")"
            )
        if self.scripted_models:
            lines.append("  model calls:" if self.model_calls else "  model calls: none")
            for r in self.model_calls:
                if r.outcome == "served":
                    what = f"served step {r.step}: {r.step_description}"
                elif r.outcome == "injected":
                    what = f"injected {r.provider} {r.fault}"
                    if r.retry_after is not None:
                        what += f" (retry_after={r.retry_after:g}s)"
                else:
                    what = f"REJECTED ({r.outcome}): {r.detail}"
                lines.append(f"    model {r.model}, request {r.index}: {what}")
            for problem in self.model_problems:
                lines.append(f"    problem: {problem}")
        lines.append("Asserted")
        if not self.assertions:
            lines.append("  (no assertions yet)")
        for a in self.assertions:
            lines.append(f"  [{a.status}] {a.name}: {a.message}")
        lines.append("Inferred (heuristics over the call log)")
        lines.append(f"  retries: {self.retries or 'none'}")
        lines.append(f"  fallbacks: {self.fallbacks or 'none'}")
        return self._redactor.text("\n".join(lines))

    def __str__(self) -> str:
        return self.summary()

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation (``json.dumps`` always works). Non-JSON values
        are converted as described in :func:`_jsonable`; caller objects are not
        modified."""
        model_calls = [r.to_dict() for r in self.model_calls]
        for model_call in model_calls:
            for tool_call in model_call["returned_tool_calls"]:
                tool_call["args"] = self._redactor.value(tool_call["args"])
        data = self._redactor.value(
            {
                "schema_version": SCHEMA_VERSION,
                "narrative": self.narrative(),
                "input": _jsonable(self.input, redactor=self._redactor),
                "observed": {
                    "answer": self._shown_answer(),
                    "exception": None
                    if self.exception is None
                    else {
                        "type": type(self.exception).__name__,
                        "message": _exc_text(self.exception),
                    },
                    "elapsed_ms": round(self.elapsed_ms, 2),
                    "deadline_seconds": self.deadline_seconds,
                    "deadline_exceeded": self.deadline_exceeded,
                    "still_running": self.still_running,
                    "cancel_requested": self.cancel_requested,
                    "cancelled": self.cancelled,
                    "calls": [c.to_dict() for c in sorted(self.calls, key=lambda c: c.index)],
                    "scenarios": [dataclasses.asdict(s) for s in self.scenarios],
                    "model_calls": model_calls,
                    "model_problems": list(self.model_problems),
                },
                "asserted": [dataclasses.asdict(a) for a in self.assertions],
                "inferred": {
                    "rule": "retry = same tool called next after it had raised; "
                    "fallback = different tool called next after a tool had raised; "
                    "calls that overlapped in time are never paired",
                    "retries": self.retries,
                    "fallbacks": [list(f) for f in self.fallbacks],
                },
                "gate": dataclasses.asdict(self.gate()),
            },
            renames=False,
        )

        assert isinstance(data, dict)
        return data
