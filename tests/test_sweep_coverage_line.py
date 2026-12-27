"""The report's first lines say how many tools a fault actually ran on (plan item 3)."""

from __future__ import annotations

import pytest

from agentprobe.errors import ProbeError
from agentprobe.sweep import ScenarioResult, SweepReport

FAULTS = ("tool_fault", "tool_error_reply")


def _row(kind: str, status: str, tool: str | None, calls: int | None = None) -> ScenarioResult:
    # A fault row's run called the tool unless said otherwise: the fault ran.
    tool_calls = (1 if kind in FAULTS else 0) if calls is None else calls
    return ScenarioResult(
        f"{tool} {kind}", status, "d", kind=kind, tool=tool, tool_calls=tool_calls
    )


def _report(*rows: ScenarioResult, tools: tuple[str, ...] = ("a", "b")) -> SweepReport:
    base = ScenarioResult("no faults (plain reply)", "pass", "replied", kind="baseline")
    return SweepReport(tools=list(tools), results=[base, *rows])


def test_no_fault_ran_is_said_on_the_second_line() -> None:
    report = _report(_row("normal_call", "untested", "a"), tools=("a",))
    line = str(report).splitlines()[1]
    assert line.startswith("No tool fault ran on a, so this report doesn't show yet")


def test_several_tools_none_faulted() -> None:
    report = _report(_row("normal_call", "untested", "a"), _row("normal_call", "untested", "b"))
    assert report.coverage_line() == (
        "No tool fault ran on any of the 2 tools, so this report doesn't show yet how the "
        "agent handles a failing tool (see Not tested)."
    )
    assert report.faulted_tools == []


def test_some_and_all() -> None:
    some = _report(_row("tool_fault", "fail", "a"), _row("tool_fault", "untested", "b", calls=0))
    assert some.coverage_line() == "Tool faults ran on 1 of 2 tools (a); not on b (see Not tested)."
    both = _report(_row("tool_fault", "pass", "a"), _row("tool_error_reply", "warn", "b"))
    assert both.coverage_line() == "Tool faults ran on both tools."
    one = _report(_row("tool_fault", "pass", "a"), tools=("a",))
    assert one.coverage_line() == "Tool faults ran on a."


def test_no_line_without_tools_or_per_tool_scenarios() -> None:
    assert _report(tools=()).coverage_line() is None
    assert _report(_row("stuck", "pass", "a")).coverage_line() is None  # a targeted sweep


def test_tools_past_max_tools_count_as_not_faulted() -> None:
    report = _report(_row("tool_fault", "pass", "a"), _row("tool_fault", "fail", "b"))
    report.untested_tools = ["c"]  # offered, but past max_tools=2
    assert report.coverage_line() == (
        "Tool faults ran on 2 of 3 tools (a and b); not on c (past max_tools)."
    )


def test_a_sweep_that_asked_for_no_fault_has_no_line() -> None:
    report = _report(_row("normal_call", "pass", "a"), _row("normal_call", "pass", "b"))
    report._faults_asked = False
    assert report.coverage_line() is None
    assert SweepReport.from_dict(report.to_dict()).coverage_line() is None
    # Saved before schema 1.1 (no record of what was asked): working normal calls and no
    # fault rows mean none was asked for.
    old = {k: v for k, v in report.to_dict().items() if k not in ("faults_asked", "faulted_tools")}
    assert SweepReport.from_dict({**old, "schema_version": "1.0"}).coverage_line() is None


def test_include_normal_call_only_says_nothing_about_faults() -> None:
    pytest.importorskip("langchain_core")
    from langchain_core.messages import HumanMessage, ToolMessage
    from langchain_core.tools import tool

    from agentprobe.sweep import sweep
    from tests.test_intercept import ProviderModel

    @tool
    def order_status(order_id: str) -> str:
        """Look up an order."""
        return "shipped"

    def careful(question: str) -> str:
        model = ProviderModel().bind_tools([order_status])
        messages: list = [HumanMessage(question)]
        for _ in range(6):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content) or "Sorry."
            for c in reply.tool_calls:
                try:
                    out = order_status.invoke(c["args"])
                except Exception as exc:  # noqa: BLE001
                    out = f"error: {type(exc).__name__}"
                messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
        return "Sorry."

    report = sweep(careful, "Where is order 42?", include=["normal_call"])
    assert report.coverage_line() is None, str(report)
    full = sweep(careful, "Where is order 42?", include=["normal_call", "tool_fault"])
    assert full.coverage_line() == "Tool faults ran on order_status."


def test_a_fault_counts_when_the_tool_ran_with_it_whatever_the_verdict() -> None:
    # Failed because the request ended before the tool was called: the fault didn't run.
    # Not tested because of a refused request after the tool was called: it did.
    report = _report(_row("tool_fault", "fail", "a", calls=0), _row("tool_fault", "untested", "b"))
    assert report.faulted_tools == ["b"]
    assert (
        report.coverage_line() == "Tool faults ran on 1 of 2 tools (b); not on a (see Not tested)."
    )


def test_the_line_shows_when_every_offered_tool_is_past_max_tools() -> None:
    report = _report(tools=())
    report.untested_tools = ["a", "b"]  # max_tools=0
    report._faults_asked = True
    assert report.coverage_line() == (
        "No tool fault ran on any of the 2 tools, so this report doesn't show yet how the "
        "agent handles a failing tool (past max_tools)."
    )


@pytest.mark.parametrize(
    "asked,faulted,rows,line",
    [
        # include=["normal_call"] and the normal call crashed: nothing was asked.
        (False, [], [_row("normal_call", "fail", "a")], None),
        # A fault run that didn't finish stopped the sweep before any fault row.
        (True, [], [_row("normal_call", "pass", "a"), _row("normal_call", "pass", "b")], "No "),
        # The run stopped after a fault ran on a.
        (True, ["a"], [_row("normal_call", "pass", "a")], "Tool faults ran on 1 of 2"),
    ],
)
def test_a_loaded_report_prints_the_line_the_sweep_printed(asked, faulted, rows, line) -> None:
    report = _report(*rows)
    report._faults_asked, report._faulted = asked, faulted
    live = report.coverage_line()
    assert (live is None) if line is None else live.startswith(line), live
    data = report.to_dict()
    assert (data["faults_asked"], data["faulted_tools"]) == (asked, faulted)
    assert SweepReport.from_dict(data).coverage_line() == live


@pytest.mark.parametrize("field,value", [("faults_asked", "yes"), ("faulted_tools", ["a", 1])])
def test_a_damaged_fault_record_is_rejected(field, value) -> None:
    data = {**_report().to_dict(), field: value}
    with pytest.raises(ProbeError, match="malformed"):
        SweepReport.from_dict(data)


def test_not_tested_is_named_only_when_the_report_has_that_section() -> None:
    # b's fault rows weren't asked for, so nothing is listed as not tested.
    report = _report(_row("tool_fault", "pass", "a"), _row("normal_call", "pass", "b"))
    report._faults_asked = True
    assert not report.gaps
    assert report.coverage_line() == "Tool faults ran on 1 of 2 tools (a); not on b."
