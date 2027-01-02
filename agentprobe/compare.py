"""Compare two sweep reports: how behaviour under failure changed between runs.

*Experimental since 1.11*: it may change in any release.

Run the sweep on the base branch and on a pull request, save both reports, then::

    python -m agentprobe compare base.json head.json

It lists scenarios that newly fail, that are no longer tested, that were fixed, that are
new or gone, and the ones whose model calls grew. It exits 1 when a scenario newly fails, or
when the newer report finds no tools where the older one found some (nothing could fail then).
Failures the base branch already had are accepted as a baseline.

Scenarios are matched by name, kind, tool and fault together, which stay the same between
runs with the same tools; several identical scenarios are compared by how many of them fail.
The scenarios the sweep runs once on a tool it picks (two calls with one failing, a model that
keeps calling tools, invalid arguments) are matched by kind alone, so adding or reordering a
tool doesn't turn an unchanged result into a new failure.
"""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from agentprobe.sweep import ScenarioResult, SweepReport

#: Statuses that mean a scenario was exercised.
_TESTED = ("pass", "fail", "warn")


@dataclass
class Change:
    """One scenario that differs between the two reports."""

    name: str
    base: ScenarioResult | None  # None: the scenario is new
    head: ScenarioResult | None  # None: the scenario is gone
    #: For several identical scenarios, how many had each status ("fail ×1, pass ×1"):
    #: one row's status would hide the change in counts.
    base_counts: str = ""
    head_counts: str = ""

    @property
    def base_status(self) -> str:
        return self.base_counts or (self.base.status if self.base else "absent")

    @property
    def head_status(self) -> str:
        return self.head_counts or (self.head.status if self.head else "absent")


@dataclass
class Comparison:
    """What changed from *base* to *head*. Each list holds the scenarios of one kind of
    change, in the head report's order (gone scenarios in the base's order)."""

    #: Failing now, and not failing in the base (passed, warned, untested or new).
    newly_failing: list[Change] = field(default_factory=list)
    #: Failing in a kind of scenario the base report's (older) AgentProbe version didn't
    #: run at all, or only on a check it didn't have: shown, but not counted as newly
    #: failing, since the change didn't cause it.
    new_in_version: list[Change] = field(default_factory=list)
    #: Tested in the base, not tested now: a coverage gap the change introduced.
    newly_untested: list[Change] = field(default_factory=list)
    #: Failing in the base, passing or warning now.
    fixed: list[Change] = field(default_factory=list)
    #: Other status changes (pass to warn, untested to pass, ...).
    other: list[Change] = field(default_factory=list)
    #: In the head report only, and not failing (a new failing scenario is newly failing).
    new: list[Change] = field(default_factory=list)
    #: In the base report only.
    gone: list[Change] = field(default_factory=list)
    #: Same status, more model calls than in the base.
    more_model_calls: list[Change] = field(default_factory=list)
    #: Tools the base report swept that this one didn't find.
    tools_gone: list[str] = field(default_factory=list)
    #: The base found tools and this run found none: the sweep couldn't attach to the
    #: agent's tools (a broken setup, usually), so every tool scenario silently vanished.
    lost_all_tools: bool = False

    @property
    def regressed(self) -> bool:
        """A scenario newly fails, or every tool the base swept was lost. The command exits
        1 when this is true."""
        return bool(self.newly_failing) or self.lost_all_tools

    @property
    def changed(self) -> bool:
        return self.lost_all_tools or any(
            (
                self.tools_gone,
                self.newly_failing,
                self.new_in_version,
                self.newly_untested,
                self.fixed,
                self.other,
                self.new,
                self.gone,
                self.more_model_calls,
            )
        )

    def _sections(self) -> list[tuple[str, list[Change]]]:
        return [
            ("Newly failing", self.newly_failing),
            ("Failing a scenario or check new in this AgentProbe version", self.new_in_version),
            ("No longer tested", self.newly_untested),
            ("Fixed", self.fixed),
            ("Other changes", self.other),
            ("New", self.new),
            ("Gone", self.gone),
            ("More model calls", self.more_model_calls),
        ]

    def __str__(self) -> str:
        if not self.changed:
            return "AgentProbe compare: no change in behaviour under failure."
        head = "REGRESSED" if self.regressed else "changed, no new failures"
        lines = [f"AgentProbe compare: {head}."]
        if self.lost_all_tools:
            lines.append(
                "No tools found in this run, but the base swept "
                f"{', '.join(self.tools_gone)}: the sweep no longer reaches the agent's tools."
            )
        elif self.tools_gone:
            lines.append(f"Tools no longer swept: {', '.join(self.tools_gone)}.")
        for title, changes in self._sections():
            if changes:
                lines.append(f"{title} ({len(changes)}):")
                lines += [f"  - {_describe(c)}" for c in changes]
        return "\n".join(lines)

    def to_markdown(self, title: str = "AgentProbe: behaviour under failure vs base") -> str:
        """The comparison as Markdown, for the GitHub Actions job summary or a PR comment."""
        from agentprobe._github_summary import bounded, cell, code, heading

        if not self.changed:
            return f"### {heading(title)}: no change\n"
        if self.newly_failing:
            verdict = f"{len(self.newly_failing)} newly failing"
        elif self.lost_all_tools:
            verdict = "no tools found"
        else:
            verdict = "changed, no new failures"
        lines = [f"### {heading(title)}: {verdict}", ""]
        if self.lost_all_tools:
            lines += [
                "**No tools found in this run**, but the base swept "
                + ", ".join(code(t) for t in self.tools_gone)
                + ": the sweep no longer reaches the agent's tools.",
                "",
            ]
        elif self.tools_gone:
            lines += [
                "Tools no longer swept: " + ", ".join(code(t) for t in self.tools_gone),
                "",
            ]
        lines += [
            "| Change | Scenario | Base | This run | Model calls | What happened now |",
            "|---|---|---|---|---:|---|",
        ]
        for section, changes in self._sections():
            for c in changes:
                calls = _calls(c)
                detail = c.head.detail if c.head else ""
                lines.append(
                    f"| {section} | {cell(c.name)} | {c.base_status} | {c.head_status} | "
                    f"{calls} | {cell(detail)} |"
                )
        return bounded("\n".join(lines) + "\n")


def compare(base: SweepReport, head: SweepReport) -> Comparison:
    """How *head* differs from *base*, scenario by scenario. A scenario's identity is its
    name, kind, tool and fault together, so two scenarios that only share a name are never
    confused; the scenarios run once on a tool the sweep picks are matched by kind. When a
    report has several scenarios with the same identity, they're compared by how many of
    them fail or go untested, not by their order, so reordering can't hide a regression."""
    old = _grouped(base)
    new = _grouped(head)
    shared = _shared_names(list(old) + list(new))
    out = Comparison()
    base_kinds = {r.kind for r in base.results}
    for key, heads in new.items():
        bases = old.get(key, [])
        label = _label(key, shared)
        if not bases and key[1] not in base_kinds and _added_since(key[1], base):
            out.new_in_version += [Change(label, None, h) for h in heads if h.status == "fail"]
            heads = [h for h in heads if h.status != "fail"]
            if not heads:
                continue
        newly = [h for h in heads if _only_new_checks(h, base)]
        failed = sum(b.status == "fail" for b in bases)
        failing = sum(h.status == "fail" for h in heads)
        if newly := newly[: max(failing - failed, 0)]:
            out.new_in_version += [Change(label, bases[0] if bases else None, h) for h in newly]
            heads = [h for h in heads if not any(h is n for n in newly)]
            if not heads:
                continue
            bases = _without_matches(bases, heads, len(newly))
        if len(heads) == 1 and len(bases) <= 1:
            _sort(out, Change(label, bases[0] if bases else None, heads[0]))
        else:
            _sort_group(out, label, bases, heads)
    for key, bases in old.items():
        if key not in new:
            out.gone += [Change(_label(key, shared), b, None) for b in bases]
    out.tools_gone = [t for t in base.tools if t not in head.tools]
    out.lost_all_tools = bool(base.tools) and not head.tools
    return out


#: A release version as AgentProbe writes it: MAJOR.MINOR.PATCH, optionally with a
#: pre-release, post-release, dev or local part ("1.12.0rc1", "1.12.0.dev3+g1a2b3c").
_VERSION = re.compile(
    r"(\d+)\.(\d+)\.(\d+)(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\+[A-Za-z0-9.]+)?"
)


def _version(text: str | None) -> tuple[int, int, int] | None:
    """The release a version string names, or None for anything else: a malformed version
    gets no allowance for scenarios added later, as with no version at all."""
    m = _VERSION.fullmatch(text or "")
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


def _added_since(kind: str, base: SweepReport) -> bool:
    """*kind* is a scenario AgentProbe added after the version that saved *base*, so that
    version couldn't have run it. Prefer the producer's supported kinds, since a development
    build can share a version with a release. For older reports use the saved version."""
    from agentprobe._sweep.kinds import _KIND_ADDED_IN

    if base._supported_kinds is not None:
        return kind in _KIND_ADDED_IN and kind not in base._supported_kinds
    added = _version(_KIND_ADDED_IN.get(kind, ""))
    saved = _version(getattr(base, "_agentprobe_version", None))
    return added is not None and saved is not None and saved < added


def _only_new_checks(head: ScenarioResult, base: SweepReport) -> bool:
    """*head* fails, and only on checks added after the release that saved *base*."""
    from agentprobe._sweep.kinds import _CAUSE_ADDED_IN

    saved = _version(getattr(base, "_agentprobe_version", None))
    if head.status != "fail" or not head.causes or saved is None:
        return False
    added = [_version(_CAUSE_ADDED_IN.get(cause, "")) for cause in head.causes]
    return all(a is not None and saved < a for a in added)


_Key = tuple[str, str, "str | None", "str | None"]

# Scenarios the sweep runs once, on a tool it picks: adding, removing or reordering the
# app's tools can change the pick, so they're matched by kind, not by the tool they used.
_ONE_PER_SWEEP = frozenset({"batch", "stuck", "invalid_args", "narration"})
_INVALID_ARGS = "model sends invalid arguments"


def _key(r: ScenarioResult) -> _Key:
    if r.kind in _ONE_PER_SWEEP:
        name = _INVALID_ARGS if r.kind == "invalid_args" else r.name
        return (name, r.kind, None, r.fault)
    return (r.name, r.kind, r.tool, r.fault)


def _grouped(report: SweepReport) -> dict[_Key, list[ScenarioResult]]:
    groups: dict[_Key, list[ScenarioResult]] = {}
    for r in report.results:
        groups.setdefault(_key(r), []).append(r)
    return groups


def _shared_names(keys: list[_Key]) -> set[str]:
    """Names that more than one identity uses: those are labelled with their kind."""
    seen: dict[str, set[_Key]] = {}
    for key in keys:
        seen.setdefault(key[0], set()).add(key)
    return {name for name, ks in seen.items() if len(ks) > 1}


def _label(key: _Key, shared: set[str]) -> str:
    name, kind = key[0], key[1]
    return f"{name} [{kind}]" if name in shared else name


def _sort(out: Comparison, change: Change) -> None:
    """File one scenario's change under the kind of change it is."""
    b, h = change.base, change.head
    assert h is not None
    before = b.status if b else "absent"
    if h.status == "fail" and before != "fail":
        out.newly_failing.append(change)
    elif h.status == "untested" and before in _TESTED:
        out.newly_untested.append(change)
    elif before == "fail" and h.status in ("pass", "warn"):
        out.fixed.append(change)
    elif b is None:
        out.new.append(change)
    elif before != h.status:
        out.other.append(change)
    elif h.model_calls > b.model_calls:
        out.more_model_calls.append(change)


def _sort_group(
    out: Comparison, label: str, bases: list[ScenarioResult], heads: list[ScenarioResult]
) -> None:
    """Scenarios that share one identity, compared by counts: more failures than the base
    had is a new failure, more untested ones a new gap, fewer failures a fix."""

    def count(rows: list[ScenarioResult], status: str) -> int:
        return sum(r.status == status for r in rows)

    def counts(rows: list[ScenarioResult]) -> str:
        if not rows:
            return "absent"
        tally: dict[str, int] = {}
        for r in rows:
            tally[r.status] = tally.get(r.status, 0) + 1
        return ", ".join(f"{status} ×{n}" for status, n in sorted(tally.items()))

    def change(head: ScenarioResult) -> Change:
        return Change(label, first, head, counts(bases), counts(heads))

    first = bases[0] if bases else None
    failing = [r for r in heads if r.status == "fail"]
    untested = [r for r in heads if r.status == "untested"]
    if count(heads, "fail") > count(bases, "fail"):
        out.newly_failing.append(change(failing[0]))
    elif count(heads, "untested") > count(bases, "untested"):
        out.newly_untested.append(change(untested[0]))
    elif count(heads, "fail") < count(bases, "fail"):
        out.fixed.append(change(heads[0]))
    elif not bases:
        out.new += [Change(label, None, h) for h in heads]
    elif sorted(r.status for r in bases) != sorted(r.status for r in heads):
        out.other.append(change(heads[0]))


def _without_matches(
    bases: list[ScenarioResult], heads: list[ScenarioResult], count: int
) -> list[ScenarioResult]:
    """*bases* without *count* rows that didn't fail, the ones *heads* has no equal for first:
    what is left is what *heads* is compared with."""
    spare = Counter(b.status for b in bases) - Counter(h.status for h in heads)
    kept = list(bases)
    for only_spare in (True, False):
        for b in bases:
            if count and b.status != "fail" and any(b is k for k in kept):
                if only_spare and not spare[b.status]:
                    continue
                kept = [k for k in kept if k is not b]
                spare[b.status] -= 1
                count -= 1
    return kept


def _calls(c: Change) -> str:
    if c.base and c.head and c.base.model_calls != c.head.model_calls:
        return f"{c.base.model_calls} → {c.head.model_calls}"
    r = c.head or c.base
    return str(r.model_calls) if r else ""


def _describe(c: Change) -> str:
    text = f"{c.name}: {c.base_status} -> {c.head_status}"
    if c.base and c.head and c.base.model_calls != c.head.model_calls:
        text += f" (model calls {c.base.model_calls} -> {c.head.model_calls})"
    if c.head and c.head.status in ("fail", "untested"):
        text += f": {c.head.detail}"
    return text


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m agentprobe compare BASE HEAD``: print the comparison, optionally add it
    to the GitHub Actions job summary, and return 1 when a scenario newly fails.

    BASE and HEAD are two report files, or two folders of reports (``AGENTPROBE_REPORT_DIR``),
    compared file by file: a report only in HEAD is compared with an empty one, so its
    failures count as new, and a report only in BASE is listed as gone. With
    ``--head-tests`` (HEAD's JUnit file), a report only in BASE whose test fails in HEAD
    counts as a new failure: the test stopped before its sweep, so nothing was checked."""
    import argparse
    from pathlib import Path

    from agentprobe._github_summary import write_step_summary
    from agentprobe.errors import ProbeError
    from agentprobe.sweep import SweepReport

    parser = argparse.ArgumentParser(
        prog="python -m agentprobe compare",
        description="Compare saved sweep reports (report.save()): two files, or two folders "
        "of reports matched by file name. Exits 1 when a scenario fails in HEAD that didn't "
        "fail in BASE.",
    )
    parser.add_argument("base", help="the report (or folder of reports) from the base branch")
    parser.add_argument("head", help="the report (or folder of reports) from this change")
    parser.add_argument(
        "--markdown", action="store_true", help="print Markdown instead of plain text"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="also add the Markdown to the GitHub Actions job summary (no-op elsewhere)",
    )
    parser.add_argument(
        "--head-tests",
        metavar="XML",
        help="HEAD's pytest --junitxml file: a sweep only in BASE then counts as a new "
        "failure when its test fails in HEAD",
    )
    args = parser.parse_args(argv)
    base, head = Path(args.base), Path(args.head)
    try:
        failing = {_case_key(t) for t in failed_tests(args.head_tests)} if args.head_tests else ()
        if base.is_dir() and head.is_dir():
            names = sorted(
                {p.name for p in head.glob("*.json")} | {p.name for p in base.glob("*.json")}
            )
            pairs = [
                (
                    name.removesuffix(".json"),
                    SweepReport.load(base / name) if (base / name).exists() else None,
                    SweepReport.load(head / name) if (head / name).exists() else None,
                )
                for name in names
            ]
            # By label, not by file name (a hash), so the cases read in order.
            pairs.sort(key=lambda p: ((p[2] or p[1]).label or p[0], p[0]))  # type: ignore[union-attr]
        else:
            pairs = [("", SweepReport.load(base), SweepReport.load(head))]
    except (OSError, ProbeError) as e:
        parser.exit(2, f"python -m agentprobe compare: error: {e}\n")
    if base.is_dir() and head.is_dir():
        unmatched = [
            (folder, name, r)
            for name, *reports in pairs
            for folder, r in zip((base.name, head.name), reports)
            if r and not r.test_id
        ]
        if unmatched:
            parser.exit(
                2,
                "python -m agentprobe compare: error: these reports can't be matched across runs "
                "safely, so nothing was compared:\n"
                + "".join(
                    f"  - {folder}/{name}.json: {_why_unmatched(r)}\n"
                    for folder, name, r in unmatched[:10]
                ),
            )
    if base.is_dir() and head.is_dir():
        only_base = {o.label for _, o, n in pairs if o and not n and o.label}
        only_head = {n.label for _, o, n in pairs if n and not o and n.label}
        same = sorted(only_base & only_head)
        keys = {r.key_id for _, *reports in pairs for r in reports if r}
        if same and len(keys) > 1:
            # The same test saved under two identities because the runs used different
            # AGENTPROBE_REPORT_KEY values (or none in one of them). Pairing by label would
            # guess, and listing each as gone and new hides the comparison: refuse.
            parser.exit(
                2,
                "python -m agentprobe compare: error: the same tests were saved under "
                "different identities in the two folders, so they can't be paired (were the "
                "runs made with different AGENTPROBE_REPORT_KEY values, or with one unset?): "
                + ", ".join(same[:5])
                + (", …" if len(same) > 5 else "")
                + "\n",
            )
    changed = sorted(only_base & only_head) if base.is_dir() and head.is_dir() else []
    if changed:
        # Same key, same test, new identity: the sweep's question or options changed, or
        # another release saved the base and told sweeps apart by fewer options. Either way
        # it's compared as one gone and one new, and said so.
        versions = [
            {
                r._agentprobe_version or "an unknown version"
                for _, *reports in pairs
                if (r := reports[side]) and r.label in changed
            }
            for side in (0, 1)
        ]
        shown = f"{', '.join(changed[:5])}{', …' if len(changed) > 5 else ''}"
        if versions[0] == versions[1]:
            text = (
                f"{shown}: the sweep's question or options changed, so it's compared as a new "
                "sweep (its failures count as new)"
            )
        else:
            text = (
                f"{shown}: compared as a new sweep (its failures count as new). The reports come "
                f"from different AgentProbe versions (base: {', '.join(sorted(versions[0]))}; "
                f"head: {', '.join(sorted(versions[1]))}), which can match sweeps by different "
                "options: make the base reports again with the head's version. If the message "
                "stays, the sweep's question or options changed"
            )
        print(text)
        if args.summary:
            write_step_summary(f"*{text}*\n")
    if not pairs:
        # Nothing to compare (a project whose tests run no sweeps): say so, not silence.
        text = f"no sweep reports in {base.name or base} or {head.name or head}: nothing to compare"
        print(text)
        if args.summary:
            write_step_summary(f"*{text}*\n")
        return 0
    regressed = False
    for name, old, new in pairs:
        if new is None:
            name = (old.label if old else "") or name
            # A changed sweep ran: it's compared as a new one, under its new identity.
            if name not in changed and _label_key(name) in failing:
                regressed = True
                text = (
                    f"{name}: this sweep ran on the base branch but not on this change, where "
                    "its test fails before the sweep finishes. Nothing was checked, so it "
                    "counts as a new failure"
                )
            else:
                text = f"{name}: in the base branch only (the test is gone or no longer sweeps)"
            print(text)
            if args.summary:
                write_step_summary(f"*{text}*\n")
            continue
        result = compare(old or SweepReport(tools=[]), new)
        regressed = regressed or result.regressed
        name = new.label or name
        title = (
            f"AgentProbe vs base: {name}" if name else "AgentProbe: behaviour under failure vs base"
        )
        if args.markdown:
            print(result.to_markdown(title))
        else:
            print(f"{name}: {result}" if name else result)
        if args.summary:
            write_step_summary(result.to_markdown(title))
    return 1 if regressed else 0


def failed_tests(junit_xml: str | os.PathLike[str]) -> set[str]:
    """The IDs (``classname::name``) of the tests that failed or errored in a pytest
    ``--junitxml`` file."""
    import xml.etree.ElementTree as ET

    from agentprobe.errors import ProbeError

    try:
        root = ET.parse(junit_xml).getroot()
    except (OSError, ET.ParseError) as e:
        raise ProbeError(f"{junit_xml}: not a readable JUnit XML file: {e}") from None
    # Well-formed XML that isn't a pytest report would read as "nothing failed": refuse it.
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    if root.tag not in ("testsuite", "testsuites") or not suites:
        raise ProbeError(
            f"{junit_xml}: not a JUnit report (expected <testsuites> or <testsuite>, "
            f"found <{root.tag}>)"
        )
    cases = list(root.iter("testcase"))
    failed = {
        f"{case.get('classname', '')}::{case.get('name', '')}"
        for case in cases
        if case.find("failure") is not None or case.find("error") is not None
    }
    # Each suite's declared totals must match what it lists, as pytest writes them: the
    # failure, error and skip counts exactly, and the test count up to the extra records
    # teardown errors add (a test that fails and then errors in teardown is listed twice).
    # A report that declares more than it lists would otherwise read as cleaner than the run.
    for suite in suites:
        listed = list(suite.iter("testcase"))
        counted = {
            "failures": sum(len(c.findall("failure")) for c in listed),
            "errors": sum(len(c.findall("error")) for c in listed),
            "skipped": sum(len(c.findall("skipped")) for c in listed),
        }
        try:
            declared = {k: int(suite.get(k, n)) for k, n in counted.items()}
            tests = int(suite.get("tests", len(listed)))
        except ValueError:
            raise ProbeError(f"{junit_xml}: a test suite's counts aren't numbers") from None
        wrong = [f"{k}={declared[k]} (lists {n})" for k, n in counted.items() if declared[k] != n]
        if not tests <= len(listed) <= tests + counted["errors"]:
            wrong.append(f"tests={tests} (lists {len(listed)})")
        if wrong:
            raise ProbeError(
                f"{junit_xml}: a test suite declares {', '.join(wrong)}; "
                "the report doesn't match the run"
            )
    return failed


def _case_key(test: str) -> str:
    """A JUnit test ID (``classname::name``) without its parameters."""
    classname, _, name = test.partition("::")
    return f"{classname}::{name.partition('[')[0]}"


def _label_key(label: str) -> str:
    """A report's label (a pytest node ID) written as :func:`_case_key` writes the test's
    JUnit ID. Parameters are left out: the label has their positions, JUnit their values."""
    path, *names = label.partition("[")[0].split("::")
    if not names:
        return ""  # a sweep run from a script
    return "::".join(
        (".".join((path.removesuffix(".py").replace("/", "."), *names[:-1])), names[-1])
    )


def newly_failing_tests(
    base_xml: str | os.PathLike[str], head_xml: str | os.PathLike[str]
) -> list[str]:
    """Tests that fail or error in *head_xml* and didn't fail in *base_xml* (new tests that
    fail count too), sorted."""
    return sorted(failed_tests(head_xml) - failed_tests(base_xml))


def tests_main(argv: Sequence[str] | None = None) -> int:
    """``python -m agentprobe compare-tests BASE.xml HEAD.xml``: exit 1 when a test fails
    on HEAD that didn't fail on BASE, 2 when a file can't be read."""
    import argparse

    from agentprobe._github_summary import code, write_step_summary
    from agentprobe._redaction import Redactor
    from agentprobe.errors import ProbeError

    parser = argparse.ArgumentParser(
        prog="python -m agentprobe compare-tests",
        description="Compare two pytest --junitxml files. Exits 1 when a test fails in HEAD "
        "that didn't fail in BASE.",
    )
    parser.add_argument("base")
    parser.add_argument("head")
    parser.add_argument("--summary", action="store_true", help="also add to the job summary")
    args = parser.parse_args(argv)
    try:
        new = newly_failing_tests(args.base, args.head)
    except ProbeError as e:
        parser.exit(2, f"python -m agentprobe compare-tests: error: {e}\n")
    if not new:
        print("No test newly fails compared with the base branch.")
        return 0
    shown = _shown_tests(new, Redactor().text)
    print(f"Newly failing tests ({len(new)}):")
    print("\n".join(f"  - {t}" for t in shown))
    if args.summary:
        lines = [f"### Tests that newly fail vs base: {len(new)}", ""]
        lines += [f"- {code(t, 300)}" for t in shown[:200]]
        if len(shown) > 200:
            lines.append(f"- and {len(shown) - 200} more")
        write_step_summary("\n".join(lines) + "\n")
    return 1


def _why_unmatched(report: SweepReport) -> str:
    """Why a saved report has no identity, in the words a user can act on."""
    from agentprobe.sweep import _UNMATCHABLE_OPTIONS

    if _UNMATCHABLE_OPTIONS in report.notes:
        return _UNMATCHABLE_OPTIONS
    if not report.label:
        return (
            "a report saved outside a pytest test or a script (python -c, a notebook): run "
            "the sweep from a test or a script file"
        )
    if "[" in report.label:
        return (
            f"{report.label}: a parametrized test without AGENTPROBE_REPORT_KEY; set the same "
            "key for both runs (the GitHub Action sets one)"
        )
    return (
        f"{report.label}: a second sweep with the same question and options as another in "
        "the same test or script; give it a different question or options"
    )


def _shown_tests(ids: list[str], redact: Any) -> list[str]:
    """Test IDs safe to show: parameters are replaced by ``[…]``, since a parameter value
    may be private, and the cases of one parametrized test are counted."""
    counts: dict[str, int] = {}
    for test in ids:
        name = test.split("[", 1)[0] + "[…]" if "[" in test else test
        counts[name] = counts.get(name, 0) + 1
    return [redact(name) + (f" ({n} cases)" if n > 1 else "") for name, n in sorted(counts.items())]


__all__ = [
    "Change",
    "Comparison",
    "compare",
    "failed_tests",
    "main",
    "newly_failing_tests",
    "tests_main",
]
