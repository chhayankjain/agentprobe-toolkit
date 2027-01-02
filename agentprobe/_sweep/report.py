"""The sweep's report: its results, how they read, and saving and loading it."""

from __future__ import annotations

import json
import os
import pathlib
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from agentprobe._redaction import Redactor
from agentprobe._sweep.causes import cause_text
from agentprobe._sweep.kinds import _FAULT_WORDS, _PASS_LABELS, _RAISING_KINDS, SCENARIO_KINDS
from agentprobe._sweep.words import _LEFT_BEHIND, _UNVERIFIED, _and, _count, _some
from agentprobe._text import exc_text
from agentprobe.errors import ProbeError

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


@dataclass(frozen=True)
class SweepCall:
    """What a test needs to run the same sweep again."""

    module: str
    agent: str
    tools_from: tuple[str, ...] = ()
    #: Names of the other options the caller set. Their values may be private.
    options: tuple[str, ...] = ()
    include: frozenset[str] | None = None


def _keep_fixed(call: SweepCall, failures: Sequence[ScenarioResult]) -> list[str]:
    """A pytest test that runs only the scenarios that failed, to paste into the project.
    The question is left out, since it may be private. Empty when the caller already runs
    just these scenarios, when none of them can be asked for on its own, and when a name in
    it looks like a secret: a report doesn't print one, and the test wouldn't work without."""
    found = {r.kind for r in failures}
    kinds = [k for k in SCENARIO_KINDS if k in found]
    if not kinds or call.include == frozenset(kinds):
        return []
    test = "test_sweep_findings_stay_fixed"
    # An agent with a name the test uses itself is imported as something else.
    agent = "agent" if call.agent in ("sweep", test) else call.agent
    args = [agent, '"your question"', f"include={json.dumps(kinds)}"]
    if call.tools_from:
        args.append(f"tools_from={json.dumps(list(call.tools_from))}")
    lines = [
        "Once it's fixed, keep it fixed: this test runs only the scenarios that failed.",
        "",
        "    from agentprobe.sweep import sweep",
        f"    from {call.module} import {call.agent}"
        + (" as agent" if agent != call.agent else ""),
        "",
        f"    def {test}():",
        "        sweep(",
        *(f"            {arg}," for arg in args),
        "        ).assert_ok()",
    ]
    if call.options:
        lines += ["", f"Pass the same {_and([f'{o}=' for o in call.options])} too."]
    return [] if any(_REDACTOR.text(line) != line for line in lines) else lines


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
    #: How to call this sweep again, for :func:`_keep_fixed`. None in a loaded report, in
    #: pytest (the test is already there) and for the command line, which prints its own.
    _call: SweepCall | None = field(default=None, repr=False, compare=False)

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
            hint = f"waive={names!r}" if self.tools else f"waive={names!r}, allow_no_tools=True"
            lines.append(
                "  assert_ok() fails until these run, or until you waive them: "
                f"report.assert_ok({hint})"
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
        if self._call is not None and (test := _keep_fixed(self._call, self.failures)):
            lines.append("")
            lines.extend(test)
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


_STATUS_WORDS = (
    ("pass", "passed"),
    ("fail", "failed"),
    ("warn", "warnings"),
    ("untested", "not tested"),
    ("n/a", "not applicable"),
)

_STATUSES = frozenset(status for status, _ in _STATUS_WORDS)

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
