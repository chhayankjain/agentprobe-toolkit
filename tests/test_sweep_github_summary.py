"""SweepReport.to_markdown() and write_github_summary(): sweep results on the Actions job page."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentprobe._github_summary import MAX_CHARS, cell
from agentprobe.sweep import ScenarioResult, SweepReport

SECRET = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"


def _report(**overrides) -> SweepReport:
    fields = {
        "tools": ["search", "lookup_order"],
        "results": [
            ScenarioResult("no faults (plain reply)", "pass", "replied", 1, kind="baseline"),
            ScenarioResult(
                "search raises an error",
                "fail",
                "raised in place of the tool, whose own code didn't run; the request ended "
                "with ToolCallAPIError: Tool API returned HTTP 503",
                1,
                1,
                kind="tool_fault",
                tool="search",
                fault="raises an error",
                error="ToolCallAPIError: Tool API returned HTTP 503",
                causes=["tool_failure"],
            ),
            ScenarioResult(
                "lookup_order: normal call",
                "untested",
                "the agent ignored the tool call",
                2,
                kind="normal_call",
                tool="lookup_order",
            ),
        ],
    }
    return SweepReport(**{**fields, **overrides})


EXPECTED = """\
### AgentProbe sweep: 1 problem found, 1 not tested

**3 scenarios:** 1 passed, 1 failed, 1 not tested. **Tools:** <code>search</code>, <code>lookup\\_order</code>

Tool faults ran on 1 of 2 tools (search); not on lookup\\_order (see Not tested).

**1. If a tool raises, the request ends** (1 scenario)
- Errors on search.
- e.g. *search raises an error*: raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503
- Usual fix: {fix}

#### Needs a look

| Result | Scenario | What happened | Model calls | Tool calls |
|---|---|---|---:|---:|
| Failed | search raises an error | raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503 | 1 | 1 |
| Not tested | lookup\\_order: normal call | the agent ignored the tool call | 2 | 0 |

Not tested scenarios fail `assert_ok()` until they run, or until you waive them: <code>assert\\_ok(waive=\\['lookup\\_order'\\])</code>

Passed: plain reply.

<details><summary>All 3 scenarios</summary>

| Result | Scenario | What happened | Model calls | Tool calls |
|---|---|---|---:|---:|
| Passed | no faults (plain reply) | replied | 1 | 0 |
| Failed | search raises an error | raised in place of the tool, whose own code didn't run; the request ended with ToolCallAPIError: Tool API returned HTTP 503 | 1 | 1 |
| Not tested | lookup\\_order: normal call | the agent ignored the tool call | 2 | 0 |

</details>
"""


def test_the_markdown_snapshot():
    from agentprobe.sweep import CAUSES

    assert _report().to_markdown() == EXPECTED.format(fix=cell(CAUSES["tool_failure"][1], 1000))


def test_a_clean_report_says_so():
    report = _report(results=_report().results[:1])
    assert report.to_markdown().startswith("### AgentProbe sweep: no failures\n")
    assert "Needs a look" not in report.to_markdown()


def test_no_tools_found_is_the_verdict():
    report = SweepReport(tools=[], results=[], notes=["the agent never called a chat model"])
    text = report.to_markdown(title="Checkout agent")
    assert text.startswith("### Checkout agent: no tools found\n")
    assert "> the agent never called a chat model" in text


def test_app_text_is_escaped_and_kept_on_one_line():
    result = ScenarioResult(
        "search raises an error",
        "fail",
        "the user got <img src=x onerror=alert(1)> | a pipe\nand a newline",
        kind="tool_fault",
        tool="search",
        causes=["raw_error"],
    )
    text = _report(results=[result]).to_markdown()
    assert "<img" not in text
    assert "&lt;img src=x onerror=alert(1)&gt; \\| a pipe and a newline" in text


def test_secrets_are_redacted_including_notes():
    result = ScenarioResult(
        "search raises an error",
        "fail",
        f"the user got the tool's raw error: key {SECRET}",
        error=f"Authorization: Bearer {SECRET}",
        kind="tool_fault",
        tool="search",
        causes=["raw_error"],
    )
    text = _report(results=[result], notes=[f"api_key={SECRET}"]).to_markdown()
    assert SECRET not in text


def test_long_details_are_cut_and_the_summary_is_bounded():
    many = [
        ScenarioResult(
            f"tool_{i} raises an error",
            "fail",
            "x" * 5000,
            kind="tool_fault",
            tool=f"tool_{i}",
            causes=["tool_failure"],
        )
        for i in range(2000)
    ]
    text = _report(tools=[f"tool_{i}" for i in range(2000)], results=many).to_markdown()
    assert len(text) < MAX_CHARS + 1_000
    assert "and 1970 more" in text
    assert "x" * 300 not in text
    assert "more: see the full report (the saved JSON report" in text


def test_nothing_is_written_outside_github_actions(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    assert _report().write_github_summary() is False
    assert list(tmp_path.iterdir()) == []


def test_the_summary_is_appended_in_github_actions(monkeypatch, tmp_path: Path):
    summary = tmp_path / "summary.md"
    summary.write_text("earlier step output\n")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert _report().write_github_summary(title="Checkout agent") is True
    assert _report().write_github_summary(title="Support agent") is True
    text = summary.read_text()
    assert text.startswith("earlier step output\n### Checkout agent: 1 problem found")
    assert "### Support agent: 1 problem found" in text


@pytest.mark.parametrize("limit", [10, 300])
def test_a_cell_never_exceeds_its_limit(limit):
    assert len(cell("y" * 1000, limit)) == limit


def test_a_cause_this_version_does_not_know_gets_a_generic_title():
    result = ScenarioResult(
        "search raises an error",
        "fail",
        "d",
        kind="tool_fault",
        tool="search",
        causes=["a_cause_added_later"],
    )
    text = _report(results=[result]).to_markdown()
    assert "**1. Problem 'a\\_cause\\_added\\_later'** (1 scenario)" in text


def test_the_cap_covers_everything_rendered_including_notes():
    notes = [f"note {i}: " + "n" * 990 for i in range(1_100)]  # about 1.1 MB of notes
    text = _report(notes=notes).to_markdown()
    assert len(text) <= MAX_CHARS
    assert text.endswith("see the full report.*\n")
    assert text.count("<details>") == text.count("</details>")


def test_a_long_details_block_is_closed_when_cut():
    from agentprobe._github_summary import bounded

    text = "### t\n\n<details><summary>All</summary>\n\n" + "| row |\n" * 20_000 + "</details>\n"
    cut = bounded(text)
    assert len(cut) <= MAX_CHARS and cut.count("<details>") == cut.count("</details>")


def test_many_reports_in_one_step_stay_under_the_step_limit(monkeypatch, tmp_path):
    from agentprobe._github_summary import STEP_LIMIT

    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    notes = [f"note {i}: " + "n" * 990 for i in range(80)]
    for i in range(20):
        assert _report(notes=notes).write_github_summary(title=f"agent {i}")
    text = summary.read_text()
    assert len(text.encode()) <= STEP_LIMIT
    assert text.count("summary for this step is full") == 1


def test_concurrent_writers_together_stay_under_the_step_limit(monkeypatch, tmp_path):
    """Two writers sharing one summary file (pytest-xdist workers) measure the room left at
    the same moment: the lock makes the second wait for the first's append."""
    import sys
    import threading

    from agentprobe import _github_summary as gs

    if sys.platform == "win32":
        pytest.skip("no file locking on Windows")
    summary = tmp_path / "summary.md"
    summary.write_text("x" * (gs.STEP_LIMIT - 80_000))  # room for one report, not two
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    both_measured = threading.Barrier(2)
    real_bounded = gs.bounded

    def bounded_after_both_measured(text, limit=gs.MAX_CHARS):
        try:
            both_measured.wait(timeout=1)  # only reached by both if nothing serializes them
        except threading.BrokenBarrierError:
            pass
        return real_bounded(text, limit)

    monkeypatch.setattr(gs, "bounded", bounded_after_both_measured)
    report = "### report\n\n" + "y" * 59_000
    writers = [threading.Thread(target=gs.write_step_summary, args=(report,)) for _ in range(2)]
    for w in writers:
        w.start()
    for w in writers:
        w.join(timeout=30)
    assert len(summary.read_bytes()) <= gs.STEP_LIMIT


def test_writers_racing_at_a_full_file_add_one_marker_and_stay_under(monkeypatch, tmp_path):
    """The marker is on disk before the lock is released: a writer that holds its file open
    a moment after unlocking can't hide the marker from the next one."""
    import contextlib
    import sys
    import threading
    import time

    from agentprobe import _github_summary as gs

    if sys.platform == "win32":
        pytest.skip("no file locking on Windows")
    summary = tmp_path / "summary.md"
    summary.write_text("x" * (gs.STEP_LIMIT - 150))  # room for the marker only
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    real_locked = gs._locked

    @contextlib.contextmanager
    def locked_then_linger(f):
        with real_locked(f):
            yield
        time.sleep(0.3)  # unlocked, file still open: unflushed text would be invisible

    monkeypatch.setattr(gs, "_locked", locked_then_linger)
    writers = [threading.Thread(target=gs.write_step_summary, args=("### r\n",)) for _ in range(2)]
    writers[0].start()
    time.sleep(0.1)
    writers[1].start()
    for w in writers:
        w.join(timeout=30)
    text = summary.read_text()
    assert len(text.encode()) <= gs.STEP_LIMIT
    assert text.count("summary for this step is full") == 1


def test_tool_names_show_exactly_and_app_markdown_is_taken_literally():
    result = ScenarioResult(
        "x",
        "fail",
        "see [docs](https://evil.example) and `rm -rf` **now**",
        kind="tool_fault",
        tool="gen|code<b>",
        causes=["raw_error"],
    )
    text = _report(tools=["gen|code<b>"], results=[result]).to_markdown()
    assert "<code>gen\\|code&lt;b&gt;</code>" in text

    assert "\\[docs\\](https&#58;//evil.example)" in text and "\\`rm -rf\\`" in text
    assert "\\*\\*now\\*\\*" in text


def test_a_long_title_keeps_its_parameter_suffix():
    title = "AgentProbe sweep: tests/" + "very_long_folder/" * 10 + "test_chat.py::test_x[route#1]"
    text = _report().to_markdown(title=title)
    first = text.splitlines()[0]
    assert "[route#1]" in first.replace("\\", "") and "…" in first


def test_warnings_are_counted_in_the_heading_and_recovery_is_explained():
    from agentprobe.sweep import _UNVERIFIED

    warn = ScenarioResult(
        "search times out",
        "warn",
        "recovery unverified: " + _UNVERIFIED,
        kind="tool_fault",
        tool="search",
    )
    text = _report(results=[_report().results[0], warn]).to_markdown()
    assert text.startswith("### AgentProbe sweep: no failures, 1 warning\n")
    assert "1 passed, 1 warning." in text
    assert "**Recovery unverified (1):**" in text


def test_names_and_urls_inside_code_are_not_parsed_as_markdown():
    from agentprobe._github_summary import code

    assert code("__init__") == "<code>\\_\\_init\\_\\_</code>"
    assert code("[x](http://e.x)") == "<code>\\[x\\](http&#58;//e.x)</code>"
