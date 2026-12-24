"""Compare two sweep reports: how behaviour under failure changed between runs.

*Experimental since 1.11*, like :mod:`agentprobe.sweep`.

Run the sweep on the base branch and on a pull request, save both reports, then::

    python -m agentprobe compare base.json head.json

It lists scenarios that newly fail, that are no longer tested, that were fixed, that are
new or gone, and the ones whose model calls grew. It exits 1 when a scenario newly fails, or
when the newer report finds no tools where the older one found some (nothing could fail then).
Failures the base branch already had are accepted as a baseline.

Scenarios are matched by name, kind, tool and fault together, which stay the same between
runs with the same tools; several identical scenarios are compared by how many of them fail.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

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
        from agentprobe._github_summary import bounded, cell

        if not self.changed:
            return f"### {cell(title, 120)}: no change\n"
        if self.newly_failing:
            verdict = f"{len(self.newly_failing)} newly failing"
        elif self.lost_all_tools:
            verdict = "no tools found"
        else:
            verdict = "changed, no new failures"
        lines = [f"### {cell(title, 120)}: {verdict}", ""]
        if self.lost_all_tools:
            lines += [
                "**No tools found in this run**, but the base swept "
                + ", ".join(f"`{cell(t, 80)}`" for t in self.tools_gone)
                + ": the sweep no longer reaches the agent's tools.",
                "",
            ]
        elif self.tools_gone:
            lines += [
                "Tools no longer swept: " + ", ".join(f"`{cell(t, 80)}`" for t in self.tools_gone),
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
    confused. When a report has several scenarios with the same identity, they're compared
    by how many of them fail or go untested, not by their order, so reordering can't hide a
    regression."""
    old = _grouped(base)
    new = _grouped(head)
    shared = _shared_names(list(old) + list(new))
    out = Comparison()
    for key, heads in new.items():
        bases = old.get(key, [])
        label = _label(key, shared)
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


_Key = tuple[str, str, "str | None", "str | None"]


def _grouped(report: SweepReport) -> dict[_Key, list[ScenarioResult]]:
    groups: dict[_Key, list[ScenarioResult]] = {}
    for r in report.results:
        groups.setdefault((r.name, r.kind, r.tool, r.fault), []).append(r)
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
    to the GitHub Actions job summary, and return 1 when a scenario newly fails."""
    import argparse

    from agentprobe._github_summary import write_step_summary
    from agentprobe.errors import ProbeError
    from agentprobe.sweep import SweepReport

    parser = argparse.ArgumentParser(
        prog="python -m agentprobe compare",
        description="Compare two saved sweep reports (report.save()). Exits 1 when a "
        "scenario fails in HEAD that didn't fail in BASE.",
    )
    parser.add_argument("base", help="the report from the base branch")
    parser.add_argument("head", help="the report from this change")
    parser.add_argument(
        "--markdown", action="store_true", help="print Markdown instead of plain text"
    )
    parser.add_argument(
        "--summary",
        action="store_true",
        help="also add the Markdown to the GitHub Actions job summary (no-op elsewhere)",
    )
    args = parser.parse_args(argv)
    try:
        result = compare(SweepReport.load(args.base), SweepReport.load(args.head))
    except (OSError, ProbeError) as e:
        parser.exit(2, f"python -m agentprobe compare: error: {e}\n")
    print(result.to_markdown() if args.markdown else result)
    if args.summary:
        write_step_summary(result.to_markdown())
    return 1 if result.regressed else 0


__all__ = ["Change", "Comparison", "compare", "main"]
