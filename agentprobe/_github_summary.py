"""Markdown for the GitHub Actions job summary (``$GITHUB_STEP_SUMMARY``).

The text is redacted before it gets here; this module only formats it. App text (scenario
details, exception messages) is escaped, because GitHub renders HTML in job summaries,
and the summary is capped well under GitHub's 1 MiB limit per step.
"""

from __future__ import annotations

import contextlib
import html
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentprobe.sweep import ScenarioResult, SweepReport

#: The most a summary may hold (GitHub accepts up to 1 MiB per step, for all writers).
MAX_CHARS = 60_000
#: The most AgentProbe writes to one step's summary file, in bytes, for all its writes
#: together: GitHub refuses a step summary over 1 MiB, and other steps' tools may add to it.
STEP_LIMIT = 512 * 1024
#: The most of one cell: details and errors are cut here.
MAX_CELL = 300

_STATUS_LABELS = {
    "fail": "Failed",
    "warn": "Warning",
    "untested": "Not tested",
    "pass": "Passed",
    "n/a": "Not applicable",
}


def bounded(text: str, limit: int = MAX_CHARS) -> str:
    """*text*, cut at a line to at most *limit* characters, with an open ``<details>``
    closed and a note saying it was cut. Applied to the whole rendered summary, so nothing
    added after the tables (notes, say) can push it over."""
    if len(text) <= limit:
        return text
    note = f"\n\n*The summary was cut at {limit:,} characters: see the full report.*\n"
    cut = text[: max(0, limit - len(note) - len("\n\n</details>"))]
    cut = cut[: cut.rfind("\n")] if "\n" in cut else cut
    if cut.count("<details>") > cut.count("</details>"):
        cut += "\n\n</details>"
    return cut + note


def cell(text: object, limit: int = MAX_CELL) -> str:
    """*text* as one Markdown table cell: on one line, at most *limit* characters, with HTML
    escaped and Markdown's own characters taken literally, so app text can't add a link,
    emphasis or a code span to the page."""
    s = " ".join(str(text).split())
    if len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return _literal(html.escape(s, quote=False))


def _literal(s: str) -> str:
    """HTML-escaped *s* with Markdown's characters escaped and URLs left unlinked (GitHub
    parses Markdown inside inline HTML too, and links bare URLs)."""
    for ch in "\\`*_[]~|":
        s = s.replace(ch, "\\" + ch)
    return s.replace("://", "&#58;//").replace("www.", "www&#46;")


def code(text: object, limit: int = 80) -> str:
    """*text* as inline code that shows exactly as written (``<code>``: Markdown code spans
    can't escape a backtick or a pipe)."""
    s = " ".join(str(text).split())
    if len(s) > limit:
        s = s[: limit - 1].rstrip() + "…"
    return f"<code>{_literal(html.escape(s, quote=False))}</code>"


def heading(title: str, limit: int = 120) -> str:
    """A heading's title, cut in the middle when long, so a parametrized case's ``[…#0]``
    suffix survives."""
    t = " ".join(str(title).split())
    if len(t) > limit:
        t = t[: limit // 2].rstrip() + "…" + t[-(limit - limit // 2 - 1) :].lstrip()
    return cell(t, len(t))


def sweep_markdown(report: SweepReport, title: str = "AgentProbe sweep") -> str:
    """The sweep report as Markdown: the verdict, the problems found and the usual fix
    for each, then the scenarios that need a look, and every scenario in a collapsed table."""
    from agentprobe._sweep import report as s
    from agentprobe._sweep.causes import CAUSES
    from agentprobe._sweep.words import _UNVERIFIED

    results = report.results
    counts = {st: sum(r.status == st for r in results) for st, _ in s._STATUS_WORDS}
    groups = report.causes()
    gaps = report.gaps
    if groups:
        verdict = f"{len(groups)} problem{'s' if len(groups) != 1 else ''} found"
    elif not report.tools:
        verdict = "no tools found"
    elif gaps:
        verdict = "incomplete"
    else:
        verdict = "no failures"
    if gaps:
        verdict += f", {len(gaps)} not tested"
    if counts["warn"]:
        verdict += f", {counts['warn']} warning{'s' if counts['warn'] != 1 else ''}"
    if groups and not report.tools:
        verdict += ", no tools found"
    parts = [_count(counts[st], word) for st, word in s._STATUS_WORDS if counts[st]]
    tools = ", ".join(code(t) for t in report.tools[:30]) or "none"
    if len(report.tools) > 30:
        tools += f" and {len(report.tools) - 30} more"
    lines = [
        f"### {heading(title)}: {verdict}",
        "",
        f"**{_count(len(results), 'scenarios')}:** {', '.join(parts) or 'none ran'}. "
        f"**Tools:** {tools}",
    ]
    coverage = report.coverage_line()
    if coverage:
        lines += ["", cell(coverage, 1000)]
    if report.untested_tools:
        n = len(report.untested_tools)
        lines.append(
            f"\n{n} more tool{'s' if n != 1 else ''} not tested, past `max_tools`: "
            + ", ".join(code(t) for t in report.untested_tools[:10])
            + (", …" if n > 10 else "")
        )
    for i, (cause, group) in enumerate(groups.items(), 1):
        # A cause this version doesn't know (a report a later 1.x saved) gets a generic title.
        name, fix = CAUSES.get(
            cause,
            (
                f"Problem {cause!r}",
                "see the documentation of the AgentProbe version that found it.",
            ),
        )
        example = next((r for r in group if r.error or r.followup), group[0])
        n = len(group)
        lines += ["", f"**{i}. {cell(name)}** ({n} scenario{'s' if n != 1 else ''})"]
        overview = s._summary(cause, group, report)
        if overview:
            lines.append(f"- {cell(overview, 1000)}")
        lines += [
            f"- e.g. *{cell(example.name)}*: {cell(s._example_detail(cause, example))}",
            f"- Usual fix: {cell(fix, 1000)}",
        ]
    attention = [r for r in results if r.status in ("fail", "warn", "untested")]
    if attention:
        lines += ["", "#### Needs a look", ""]
        lines += _table(attention, MAX_CHARS // 2)
    if gaps:
        names = sorted({r.tool or r.name for r in gaps if not r.refused})
        names += sorted({k for r in gaps for k in r.refused} - set(names))
        hint = f"waive={names!r}" if report.tools else f"waive={names!r}, allow_no_tools=True"
        lines += [
            "",
            "Not tested scenarios fail `assert_ok()` until they run, or until you waive them: "
            + code(f"assert_ok({hint})", 500),
        ]
    unverified = [r for r in results if r.status == "warn" and r.detail.endswith(_UNVERIFIED)]
    if unverified:
        lines += [
            "",
            f"**Recovery unverified ({len(unverified)}):** the app answered these failures "
            "itself, without asking the model again, so the model never saw the error. Check "
            "that reply is what you want users to see.",
        ]
    unused = [r for r in results if r.status == "warn" and r.kind == "tool_slow"]
    if unused:
        lines += [
            "",
            f"**Slow tool result not used ({len(unused)}):** the app replied without waiting "
            "for the tool's result. Check that the reply tells the user the tool didn't finish.",
        ]
    passed = s._passed_summary(results)
    if passed:
        lines += ["", f"Passed: {cell(passed, 1000)}."]
    lines += ["", f"<details><summary>All {_count(len(results), 'scenarios')}</summary>", ""]
    used = sum(len(line) + 1 for line in lines)
    lines += _table(results, MAX_CHARS - used - 200)
    lines += ["", "</details>"]
    for note in report.notes:
        lines += ["", f"> {cell(s._REDACTOR.text(note), 1000)}"]  # notes aren't redacted yet
    return bounded("\n".join(lines) + "\n")


def _table(results: Sequence[ScenarioResult], budget: int) -> list[str]:
    rows = [
        "| Result | Scenario | What happened | Model calls | Tool calls |",
        "|---|---|---|---:|---:|",
    ]
    used = sum(len(r) + 1 for r in rows)
    for n, r in enumerate(results):
        row = (
            f"| {_STATUS_LABELS.get(r.status, cell(r.status))} | {cell(r.name)} | "
            f"{cell(r.detail)} | {r.model_calls} | {r.tool_calls} |"
        )
        if used + len(row) + 1 > budget:
            rows.append(
                f"| | *and {len(results) - n} more: see the full report (the saved JSON report, "
                "or the sweep's printed table in the job log)* | | | |"
            )
            break
        rows.append(row)
        used += len(row) + 1
    return rows


def _count(n: int, word: str) -> str:
    """``1 warning``, ``2 warnings``; status words that aren't nouns (``passed``) as given."""
    return f"{n} {word[:-1] if n == 1 and word in ('warnings', 'scenarios') else word}"


def write_step_summary(markdown: str) -> bool:
    """Append *markdown* to the GitHub Actions job summary. Returns False, writing
    nothing, outside GitHub Actions (``GITHUB_STEP_SUMMARY`` unset)."""
    path = os.environ.get("GITHUB_STEP_SUMMARY")
    if not path:
        return False
    with Path(path).open("a+", encoding="utf-8") as f:
        # The size check and the append happen under one lock, so writers sharing the file
        # (pytest-xdist workers) can't both claim the same room. (No lock on Windows, where
        # fcntl doesn't exist; the GitHub Action runs on Linux and macOS.)
        with _locked(f):
            f.seek(0, os.SEEK_END)
            room = STEP_LIMIT - f.tell()
            full = f"\n*{_FULL}*\n"
            if room <= len(full.encode()) + 200:
                # The file is (nearly) full: say so once, then add nothing more.
                f.seek(0)
                if room > len(full.encode()) and _FULL not in f.read():
                    f.seek(0, os.SEEK_END)
                    f.write(full)
                    f.flush()  # inside the lock, so the next writer sees it
                return True
            markdown = bounded(markdown, min(MAX_CHARS, room - len(full.encode()) - 2))
            data = markdown if markdown.endswith("\n") else markdown + "\n"
            while len(data.encode()) + 1 > room - len(full.encode()):  # multi-byte text
                data = bounded(data, len(data) * 9 // 10)
            f.seek(0, os.SEEK_END)
            f.write(data + "\n")
            f.flush()
    return True


_OUTCOME_LABELS = {
    "passed": "Passed",
    "gate_failed": "Failed: gate",
    "failed": "Failed",
    "error": "Error",
    "skipped": "Skipped",
    "xfailed": "Expected failure",
    "xpassed": "Unexpectedly passed",
}
#: Outcomes that failed the test. A strict XPASS is reported as "failed"; a non-strict
#: one passes, as pytest counts it.
_FAILED = ("gate_failed", "failed", "error")
_COUNT_ORDER = ("failed", "passed", "skipped", "xfailed", "xpassed")
_COUNT_WORDS = {
    "failed": "failed",
    "passed": "passed",
    "skipped": "skipped",
    "xfailed": "expected failures",
    "xpassed": "unexpectedly passed",
}
#: The most of one test's narrative shown in the summary.
MAX_NARRATIVE = 2_000


def pytest_markdown(entries: Sequence[dict[str, Any]], worker: str | None = None) -> str:
    """The tests that used the ``probe`` fixture as Markdown: how many failed, a table of
    every test with its gate verdict, and what happened in each failed test. *entries* are
    the plugin's report entries, already redacted."""
    failed = [e for e in entries if e["outcome"] in _FAILED]
    counts = {k: 0 for k in _COUNT_ORDER}
    for e in entries:
        key = "failed" if e["outcome"] in _FAILED else e["outcome"]
        counts[key if key in counts else "passed"] += 1
    head = ", ".join(
        f"{n} {_COUNT_WORDS[k].removesuffix('s') if n == 1 and k == 'xfailed' else _COUNT_WORDS[k]}"
        for k, n in counts.items()
        if n
    )
    title = "AgentProbe tests" + (f" ({cell(worker, 40)})" if worker else "")
    lines = [f"### {title}: {head}", ""]
    rows = ["| Result | Test | Gate |", "|---|---|---|"]
    budget = MAX_CHARS // 2
    used = 0
    ordered = failed + [e for e in entries if e["outcome"] not in _FAILED]
    for n, e in enumerate(ordered):
        row = (
            f"| {_OUTCOME_LABELS.get(e['outcome'], cell(e['outcome']))} | "
            f"{cell(e['test'], 200)} | {_gate(e.get('gate'))} |"
        )
        if used + len(row) > budget:
            rows.append(f"| | *and {len(ordered) - n} more: see the JSON report* | |")
            break
        rows.append(row)
        used += len(row) + 1
    lines += rows
    used = sum(len(line) + 1 for line in lines)
    for e in failed:
        narratives = [r.get("narrative") or "" for r in e.get("results", [])]
        text = "\n\n".join(t for t in narratives if t) or "(no run finished in this test)"
        if len(text) > MAX_NARRATIVE:
            text = text[: MAX_NARRATIVE - 1].rstrip() + "…"
        block = [
            "",
            f"<details><summary>What happened: {cell(e['test'], 200)}</summary>",
            "",
            f"<pre>{html.escape(text, quote=False)}</pre>",
            "",
            "</details>",
        ]
        size = sum(len(line) + 1 for line in block)
        if used + size > MAX_CHARS:
            lines += ["", "*More failed tests: see the JSON report (`--agentprobe-report`).*"]
            break
        lines += block
        used += size
    return bounded("\n".join(lines) + "\n")


def _gate(gate: dict[str, Any] | None) -> str:
    if gate is None:
        return "didn't run"
    verdict = "passed" if gate["passed"] else "failed"
    text = (
        f"{verdict}: scenarios {gate['scenarios_exercised']}/{gate['scenarios_required']}, "
        f"assertions {gate['assertions_passed']}/{gate['assertions_required']}"
    )
    if gate["failures"]:
        from agentprobe._redaction import Redactor

        text += "; " + "; ".join(Redactor().text(f) for f in gate["failures"])
    return cell(text)


@contextlib.contextmanager
def _locked(f: Any) -> Iterator[None]:
    try:
        import fcntl
    except ImportError:  # Windows
        yield
        return
    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
    try:
        yield
    finally:
        fcntl.flock(f.fileno(), fcntl.LOCK_UN)


_FULL = "The AgentProbe summary for this step is full: see the reports in the artifact."
