"""agentprobe.compare and ``python -m agentprobe compare``: behaviour under failure, base vs head."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from agentprobe.__main__ import main as cli
from agentprobe.compare import compare
from agentprobe.sweep import ScenarioResult, SweepReport


def _r(name: str, status: str, calls: int = 1, detail: str = "") -> ScenarioResult:
    return ScenarioResult(name, status, detail or f"{status} detail", calls, kind="tool_fault")


def _report(*results: ScenarioResult) -> SweepReport:
    return SweepReport(tools=["search"], results=list(results))


BASE = _report(
    _r("no faults (plain reply)", "pass"),
    _r("search times out", "pass"),
    _r("search raises an error", "fail"),
    _r("search is rate limited", "pass"),
    _r("model keeps calling tools", "pass", calls=4),
    _r("search returns nothing", "pass"),
    _r("old scenario", "pass"),
)
HEAD = _report(
    _r("no faults (plain reply)", "pass"),
    _r("search times out", "fail", detail="the request ended with ToolCallTimeout"),
    _r("search raises an error", "fail"),  # a failure the base already had
    _r("search is rate limited", "untested"),
    _r("model keeps calling tools", "pass", calls=17),
    _r("search returns nothing", "warn"),
    _r("new scenario", "pass"),
    _r("another new one", "fail"),
)


def _names(changes):
    return [c.name for c in changes]


def test_each_change_is_sorted_into_one_kind():
    result = compare(BASE, HEAD)
    assert _names(result.newly_failing) == ["search times out", "another new one"]
    assert _names(result.newly_untested) == ["search is rate limited"]
    assert _names(result.fixed) == []
    assert _names(result.other) == ["search returns nothing"]
    assert _names(result.new) == ["new scenario"]
    assert _names(result.gone) == ["old scenario"]
    assert _names(result.more_model_calls) == ["model keeps calling tools"]
    assert result.regressed


def test_an_unchanged_failure_is_a_baseline_not_a_regression():
    result = compare(BASE, BASE)
    assert not result.changed and not result.regressed
    assert str(result) == "AgentProbe compare: no change in behaviour under failure."


def test_a_fixed_failure_is_reported_and_is_not_a_regression():
    head = _report(*[_r(r.name, "pass") if r.status == "fail" else r for r in BASE.results])
    result = compare(BASE, head)
    assert _names(result.fixed) == ["search raises an error"]
    assert not result.regressed


def test_the_text_and_markdown_name_every_change():
    result = compare(BASE, HEAD)
    text = str(result)
    assert text.startswith("AgentProbe compare: REGRESSED.")
    assert "search times out: pass -> fail: the request ended with ToolCallTimeout" in text
    assert "model keeps calling tools: pass -> pass (model calls 4 -> 17)" in text
    md = result.to_markdown()
    assert md.startswith("### AgentProbe: behaviour under failure vs base: 2 newly failing\n")
    assert "| Newly failing | search times out | pass | fail | 1 |" in md
    assert "| More model calls | model keeps calling tools | pass | pass | 4 → 17 |" in md
    assert "| Gone | old scenario | pass | absent |" in md


def test_markdown_escapes_app_text():
    head = _report(_r("search times out", "fail", detail="<script>x</script> | y"))
    md = compare(_report(_r("search times out", "pass")), head).to_markdown()
    assert "<script>" not in md and "&lt;script&gt;x&lt;/script&gt; \\| y" in md


@pytest.fixture
def files(tmp_path: Path) -> tuple[str, str]:
    base, head = tmp_path / "base.json", tmp_path / "head.json"
    BASE.save(base)
    HEAD.save(head)
    return str(base), str(head)


def test_the_command_exits_1_on_new_failures_and_0_otherwise(files, capsys):
    base, head = files
    assert cli(["compare", base, head]) == 1
    assert "REGRESSED" in capsys.readouterr().out
    assert cli(["compare", base, base]) == 0
    assert "no change" in capsys.readouterr().out


def test_the_command_writes_markdown_and_the_job_summary(files, capsys, monkeypatch, tmp_path):
    base, head = files
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert cli(["compare", base, head, "--markdown", "--summary"]) == 1
    assert capsys.readouterr().out.startswith("### AgentProbe: behaviour under failure vs base")
    assert "| Newly failing | search times out |" in summary.read_text()


def test_a_missing_or_bad_file_is_a_usage_error(files, tmp_path, capsys):
    base, _ = files
    bad = tmp_path / "bad.json"
    bad.write_text("{}")
    for args in (["compare", base, str(tmp_path / "missing.json")], ["compare", base, str(bad)]):
        with pytest.raises(SystemExit) as exc:
            cli(args)
        assert exc.value.code == 2
    assert "not an AgentProbe sweep report" in capsys.readouterr().err


def test_no_command_prints_usage(capsys):
    assert cli([]) == 0
    assert "compare BASE HEAD" in capsys.readouterr().out
    assert cli(["nope"]) == 2


def test_python_dash_m_runs_it(files):
    base, head = files
    done = subprocess.run(
        [sys.executable, "-m", "agentprobe", "compare", base, head],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 1, done.stderr
    assert "Newly failing (2):" in done.stdout


def test_scenarios_with_the_same_name_are_all_compared():
    base = _report(_r("search times out", "pass"))
    head = _report(_r("search times out", "fail"), _r("search times out", "pass"))
    assert _names(compare(base, head).newly_failing) == ["search times out"]
    flipped = _report(_r("search times out", "pass"), _r("search times out", "fail"))
    assert _names(compare(base, flipped).newly_failing) == ["search times out"]


def test_order_never_hides_a_regression_between_scenarios_that_share_a_name():
    def r(kind, status):
        return ScenarioResult("search check", status, "d", 1, kind=kind, tool="search")

    base = _report(r("tool_fault", "fail"), r("tool_empty", "pass"))
    head = _report(r("tool_empty", "fail"), r("tool_fault", "pass"))  # reordered, swapped
    result = compare(base, head)
    assert _names(result.newly_failing) == ["search check [tool_empty]"]
    assert _names(result.fixed) == ["search check [tool_fault]"]
    assert result.regressed


def test_identical_scenarios_are_compared_by_count_not_position():
    base = _report(_r("x", "fail"), _r("x", "pass"))
    assert not compare(base, _report(_r("x", "pass"), _r("x", "fail"))).changed
    assert compare(base, _report(_r("x", "fail"), _r("x", "fail"))).regressed
    assert _names(compare(base, _report(_r("x", "pass"), _r("x", "pass"))).fixed) == ["x"]


def _junit(path: Path, **cases: str) -> str:
    body = "".join(
        f'<testcase classname="tests.test_a" name="{name}">'
        + ("" if outcome == "pass" else f"<{outcome} message='x'/>")
        + "</testcase>"
        for name, outcome in cases.items()
    )
    path.write_text(f'<testsuites><testsuite name="pytest">{body}</testsuite></testsuites>')
    return str(path)


def test_compare_tests_finds_tests_that_newly_fail(tmp_path, capsys):
    from agentprobe.compare import newly_failing_tests

    base = _junit(tmp_path / "b.xml", test_x="failure", test_y="pass", test_z="skipped")
    head = _junit(tmp_path / "h.xml", test_x="failure", test_y="error", test_new="failure")
    assert newly_failing_tests(base, head) == ["tests.test_a::test_new", "tests.test_a::test_y"]
    assert cli(["compare-tests", base, head]) == 1
    assert "tests.test_a::test_y" in capsys.readouterr().out
    assert cli(["compare-tests", base, base]) == 0


def test_compare_tests_rejects_an_unreadable_file(tmp_path):
    bad = tmp_path / "bad.xml"
    bad.write_text("<testsuites")
    with pytest.raises(SystemExit) as exc:
        cli(["compare-tests", str(bad), str(bad)])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "xml", ["<report><result/></report>", "<testsuites></testsuites>", "<html><body/></html>"]
)
def test_compare_tests_rejects_xml_that_is_not_a_junit_report(tmp_path, xml, capsys):
    good = _junit(tmp_path / "good.xml", test_x="pass")
    other = tmp_path / "other.xml"
    other.write_text(xml)
    for args in (["compare-tests", good, str(other)], ["compare-tests", str(other), good]):
        with pytest.raises(SystemExit) as exc:
            cli(args)
        assert exc.value.code == 2
    assert "not a JUnit report" in capsys.readouterr().err


def test_a_group_shows_its_counts_not_one_rows_status():
    """One of two identical scenarios newly failing read "fail -> fail"."""
    worse = compare(
        _report(_r("x", "fail"), _r("x", "pass")), _report(_r("x", "fail"), _r("x", "fail"))
    )
    assert "x: fail ×1, pass ×1 -> fail ×2" in str(worse)
    assert "| fail ×1, pass ×1 | fail ×2 |" in worse.to_markdown()


def test_the_compare_table_is_bounded():
    from agentprobe._github_summary import MAX_CHARS

    head = _report(*[_r(f"tool_{i} times out", "fail", detail="x" * 300) for i in range(5_000)])
    assert len(compare(_report(), head).to_markdown()) <= MAX_CHARS


def test_compare_tests_never_prints_a_parameter_value(tmp_path, capsys, monkeypatch):
    private = "jane.doe-4111-1111-1111-1111"
    base = _junit(tmp_path / "b.xml", test_x="pass")
    head = tmp_path / "h.xml"
    head.write_text(
        '<testsuites><testsuite name="pytest" tests="3" failures="2">'
        f'<testcase classname="tests.test_a" name="test_chat[{private}]"><failure/></testcase>'
        '<testcase classname="tests.test_a" name="test_chat[other]"><failure/></testcase>'
        '<testcase classname="tests.test_a" name="test_x"/>'
        "</testsuite></testsuites>"
    )
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert cli(["compare-tests", base, str(head), "--summary"]) == 1
    out = capsys.readouterr().out
    assert private not in out and private not in summary.read_text()
    assert "tests.test_a::test_chat[…] (2 cases)" in out


@pytest.mark.parametrize(
    "suite",
    [
        '<testsuite name="pytest" tests="1" failures="1"></testsuite>',
        '<testsuite name="pytest" tests="2" errors="1">'
        '<testcase classname="a" name="b"/><testcase classname="a" name="c"/></testsuite>',
        '<testsuite name="pytest" tests="x"><testcase classname="a" name="b"/></testsuite>',
        # declares two failures, lists one failing case
        '<testsuite name="pytest" tests="2" failures="2">'
        '<testcase classname="a" name="b"><failure/></testcase></testsuite>',
    ],
)
def test_compare_tests_rejects_a_report_whose_counts_disagree(tmp_path, suite):
    bad = tmp_path / "bad.xml"
    bad.write_text(f"<testsuites>{suite}</testsuites>")
    good = _junit(tmp_path / "good.xml", test_x="pass")
    with pytest.raises(SystemExit) as exc:
        cli(["compare-tests", good, str(bad)])
    assert exc.value.code == 2


def test_a_real_pytest_report_with_every_outcome_is_accepted(tmp_path):
    """pytest's own totals match its records for every outcome, teardown errors included."""
    import subprocess
    import sys

    (tmp_path / "test_mix.py").write_text(
        "import pytest\n\n"
        "@pytest.fixture\ndef bad_teardown():\n    yield\n    raise RuntimeError('x')\n\n"
        "def test_pass(): pass\n"
        "def test_fail(): assert False\n"
        "def test_skip(): pytest.skip('no')\n"
        "@pytest.mark.xfail\ndef test_xfail(): assert False\n"
        "@pytest.mark.xfail(strict=True)\ndef test_xpass_strict(): pass\n"
        "def test_teardown_after_fail(bad_teardown): assert False\n"
    )
    xml = tmp_path / "out.xml"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "no:agentprobe",
            f"--junitxml={xml}",
            str(tmp_path / "test_mix.py"),
        ],
        cwd=tmp_path,
        capture_output=True,
        check=False,
    )
    from agentprobe.compare import failed_tests

    assert len(failed_tests(xml)) == 3  # test_fail, test_xpass_strict, test_teardown_after_fail


def test_losing_every_tool_is_a_regression_and_losing_some_is_reported():
    lost = compare(BASE, SweepReport(tools=[], results=[_r("no faults (plain reply)", "pass")]))
    assert lost.lost_all_tools and lost.regressed
    assert "No tools found in this run, but the base swept search" in str(lost)
    assert "**No tools found in this run**" in lost.to_markdown()
    base_two = SweepReport(tools=["search", "refund"], results=[_r("x", "pass")])
    fewer = compare(base_two, SweepReport(tools=["search"], results=[_r("x", "pass")]))
    assert fewer.tools_gone == ["refund"] and not fewer.regressed and fewer.changed
    assert "Tools no longer swept: refund." in str(fewer)


def _picked(tool: str, stuck: str = "fail") -> SweepReport:
    """The scenarios the sweep runs once, on a tool it picks."""
    return SweepReport(
        tools=["alpha", "beta", tool],
        results=[
            ScenarioResult("model keeps calling tools", stuck, "d", 3, kind="stuck", tool=tool),
            ScenarioResult("two tool calls, one fails", "pass", "d", 2, kind="batch", tool=tool),
            ScenarioResult(
                f"model sends invalid arguments to {tool}",
                "pass",
                "d",
                2,
                kind="invalid_args",
                tool=tool,
            ),
        ],
    )


def test_a_different_picked_tool_is_not_a_new_failure():
    """A PR that adds or reorders a tool can change which tool those scenarios use: an
    unchanged failure there is still the base's failure, not a regression."""
    result = compare(_picked("alpha"), _picked("aardvark"))
    assert not result.regressed and not result.changed, str(result)


def test_a_picked_scenario_that_newly_fails_is_still_a_regression():
    result = compare(_picked("alpha", stuck="pass"), _picked("aardvark", stuck="fail"))
    assert _names(result.newly_failing) == ["model keeps calling tools"]
    assert result.regressed


# ---- a scenario kind added after the release that saved the base ------------------------

_NARRATED = "model narrates a tool call, then returns an empty reply"


def _saved(version: str, *results: ScenarioResult) -> SweepReport:
    data = SweepReport(tools=["search"], results=list(results)).to_dict()
    data.pop("supported_kinds")  # reports written before schema 1.1
    data["agentprobe_version"] = version
    return SweepReport.from_dict(data)


def _narration(status: str) -> ScenarioResult:
    return ScenarioResult(_NARRATED, status, f"{status} detail", 1, kind="narration")


@pytest.mark.parametrize(
    ("version", "base_has_kind", "regressed"),
    [
        ("1.11.0", False, False),  # 1.11.0 never ran it: shown, not counted
        ("1.12.0", False, True),  # a release that runs it saved no row: counts
        ("1.11.0", True, True),  # the base ran it (main before the release): counts
        ("not a version", False, True),  # unreadable: counts
        ("1.11.0???", False, True),  # a valid release only as a prefix: counts
        ("1.11.0rc1", False, False),  # a pre-release of 1.11.0 never ran it either
    ],
)
def test_a_failure_of_a_kind_the_base_release_never_ran(version, base_has_kind, regressed):
    base_rows = [_r("no faults (plain reply)", "pass")]
    if base_has_kind:
        base_rows.append(_narration("pass"))
    base = _saved(version, *base_rows)
    head = _report(_r("no faults (plain reply)", "pass"), _narration("fail"))
    result = compare(base, head)
    assert result.regressed is regressed
    if regressed:
        assert _names(result.newly_failing) == [_NARRATED]
    else:
        assert _names(result.new_in_version) == [_NARRATED] and not result.newly_failing
        assert "Failing a scenario or check new in this AgentProbe version (1)" in str(result)
        assert "changed, no new failures" in str(result)
        assert "new in this AgentProbe version" in result.to_markdown()


def test_saving_a_base_that_excluded_narration_does_not_hide_a_regression(tmp_path):
    base = _report(_r("no faults (plain reply)", "pass"))
    head = _report(*base.results, _narration("fail"))
    path = tmp_path / "base.json"
    base.save(path)
    assert compare(SweepReport.load(path), head).regressed


def test_rewriting_a_report_with_no_version_keeps_it_unknown(tmp_path):
    data = SweepReport(tools=["search"], results=[_r("no faults (plain reply)", "pass")]).to_dict()
    data.pop("supported_kinds")
    data.pop("agentprobe_version")  # a file that didn't say which version wrote it
    path = tmp_path / "base.json"
    SweepReport.from_dict(data).save(path)  # loaded and written out again
    assert json.loads(path.read_text())["agentprobe_version"] == ""
    head = _report(_r("no faults (plain reply)", "pass"), _narration("fail"))
    assert compare(SweepReport.load(path), head).regressed


def test_a_live_base_report_counts_every_failure():
    base = _report(_r("no faults (plain reply)", "pass"))  # made by this code: no version
    head = _report(_r("no faults (plain reply)", "pass"), _narration("fail"))
    assert compare(base, head).regressed


def test_every_scenario_kind_since_1_11_records_its_release():
    from agentprobe.sweep import _KIND_ADDED_IN, SCENARIO_KINDS

    released_in_1_11 = {
        "normal_call", "tool_fault", "tool_empty", "unknown_tool", "invalid_args",
        "batch", "stuck", "empty_reply", "tool_error_reply", "tool_slow",
    }  # fmt: skip
    assert set(SCENARIO_KINDS) - released_in_1_11 <= set(_KIND_ADDED_IN), (
        "a new scenario kind needs its first release in sweep._KIND_ADDED_IN, so comparing "
        "with a report an older release saved doesn't count its failures as new"
    )


def _saved_by(version, *results):
    report = _report(*results)
    report._agentprobe_version = version
    return report


@pytest.mark.parametrize(
    ("version", "causes", "listed"),
    [
        ("1.11.0", ["unpaired_tool_call"], "new_in_version"),
        # The older release would have failed this one too.
        ("1.11.0", ["unpaired_tool_call", "empty_answer"], "newly_failing"),
        ("1.12.0", ["unpaired_tool_call"], "newly_failing"),
        (None, ["unpaired_tool_call"], "newly_failing"),
    ],
)
def test_a_check_the_base_release_did_not_have_is_listed_separately(version, causes, listed):
    def row(status, causes=()):
        return ScenarioResult(
            "f: raises", status, "d", kind="tool_fault", tool="f", causes=list(causes)
        )

    result = compare(_saved_by(version, row("warn")), _report(row("fail", causes)))
    assert _names(getattr(result, listed)) == ["f: raises"]
    assert result.regressed is (listed == "newly_failing")
    # Already failing for another reason: nothing new.
    before = _saved_by(version, row("fail", ["crash"]))
    assert not compare(before, _report(row("fail", causes))).regressed


@pytest.mark.parametrize(
    ("before", "now", "new_in_version", "listed"),
    [
        (["pass", "pass"], ["new", "untested"], 1, "newly_untested"),
        (["pass", "pass"], ["new", "old"], 1, "newly_failing"),
        (["fail", "pass"], ["new", "new"], 1, None),
        (["warn", "untested"], ["new", "untested"], 1, None),
        (["pass", "pass"], ["new", "new"], 2, None),
        (["untested", "untested", "pass"], ["new", "new", "untested"], 2, None),
        (["pass", "untested", "untested"], ["new", "new", "untested"], 2, None),
        (["fail", "pass"], ["new", "pass"], 0, None),
    ],
)
def test_the_rest_of_a_group_is_compared_without_the_new_check(before, now, new_in_version, listed):
    def row(status):
        causes = {"new": ["unpaired_tool_call"], "old": ["empty_answer"]}.get(status, [])
        status = "fail" if causes else status
        return ScenarioResult("f: raises", status, "d", kind="tool_fault", tool="f", causes=causes)

    result = compare(_saved_by("1.11.0", *map(row, before)), _report(*map(row, now)))
    assert len(result.new_in_version) == new_in_version
    changed = [
        name
        for name in ("newly_failing", "newly_untested", "fixed", "new", "other", "gone")
        if getattr(result, name)
    ]
    assert changed == ([listed] if listed else [])


@pytest.mark.parametrize(
    ("label", "junit"),
    [
        ("tests/test_a.py::test_x", "tests.test_a::test_x"),
        ("test_a.py::TestA::TestB::test_x[customer#0]", "test_a.TestA.TestB::test_x[a::b[c]]"),
        ("tests/a/test_a.py::test_x[#1]", "tests.a.test_a::test_x[1]"),
    ],
)
def test_a_report_label_and_its_junit_id_give_the_same_key(label, junit):
    from agentprobe.compare import _case_key, _label_key

    assert _label_key(label) == _case_key(junit)


def test_a_script_label_matches_no_test():
    from agentprobe.compare import _label_key

    assert _label_key("_cli.py") == ""
