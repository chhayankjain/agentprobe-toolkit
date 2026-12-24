"""The pytest plugin lists tests that used the ``probe`` fixture on the GitHub Actions job page."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentprobe._github_summary import MAX_CHARS, pytest_markdown

pytest_plugins = ["pytester"]

TESTS = """
def lookup(q):
    return f"result for {q}"

def test_handles_a_timeout(probe):
    tools = probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1, with_="timeout")
    def agent(q):
        try:
            return tools["lookup"](q)
        except Exception:
            return "lookup is unavailable"
    probe.run(agent, "order 42").assert_answer_contains("unavailable")

def test_never_calls_the_tool(probe):
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(lambda q: "I guessed <b>bold</b>", "order 42")

def test_without_the_fixture():
    pass
"""


@pytest.fixture
def summary(pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch) -> Path:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(TESTS)
    path = pytester.path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(path))
    return path


def test_the_job_page_lists_probe_tests_and_what_happened(
    pytester: pytest.Pytester, summary: Path
) -> None:
    pytester.runpytest().assert_outcomes(passed=2, failed=1)
    text = summary.read_text().replace("\\", "")  # Markdown escapes (test\\_name) removed
    assert text.startswith("### AgentProbe tests: 1 failed, 1 passed\n")
    rows = [line for line in text.splitlines() if line.startswith("| ")][1:]  # no header
    assert rows[0].startswith("| Failed: gate | ")  # failed tests come first
    assert "test_never_calls_the_tool" in rows[0] and "not exercised" in rows[0]
    assert rows[1].startswith("| Passed | ") and "test_handles_a_timeout" in rows[1]
    assert len(rows) == 2
    assert "test_without_the_fixture" not in text
    assert "<details><summary>What happened: " in text
    assert "&lt;b&gt;bold&lt;/b&gt;" in text and "<b>bold" not in text


def test_off_writes_nothing(pytester: pytest.Pytester, summary: Path) -> None:
    pytester.runpytest("--agentprobe-summary=off").assert_outcomes(passed=2, failed=1)
    assert not summary.exists()


def test_nothing_is_written_outside_github_actions(
    pytester: pytest.Pytester, summary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GITHUB_STEP_SUMMARY")
    pytester.runpytest().assert_outcomes(passed=2, failed=1)
    assert not summary.exists()


def test_a_session_without_probe_tests_writes_nothing(
    pytester: pytest.Pytester, summary: Path
) -> None:
    pytester.runpytest("-k", "without_the_fixture").assert_outcomes(passed=1)
    assert not summary.exists()


def test_the_json_report_is_unchanged_by_the_summary(
    pytester: pytest.Pytester, summary: Path
) -> None:
    pytester.runpytest("--agentprobe-report=report.json")
    with_summary = (pytester.path / "report.json").read_text()
    pytester.runpytest("--agentprobe-report=report.json", "--agentprobe-summary=off")
    assert (pytester.path / "report.json").read_text().count('"test":') == with_summary.count(
        '"test":'
    )


def _entry(n: int, outcome: str = "gate_failed") -> dict:
    gate = {
        "passed": False,
        "failures": ["scenario lookup:fail_first(1) not exercised"],
        "scenarios_exercised": 0,
        "scenarios_required": 1,
        "assertions_passed": 0,
        "assertions_required": 0,
    }
    return {
        "test": f"tests/test_a.py::test_{n}",
        "outcome": outcome,
        "gate": gate,
        "results": [{"narrative": "x" * 10_000}],
    }


def test_the_summary_is_bounded():
    text = pytest_markdown([_entry(n) for n in range(5_000)])
    assert len(text) <= MAX_CHARS + 1_000
    assert "more: see the JSON report" in text
    assert "x" * 2_001 not in text


def test_an_xdist_worker_names_itself():
    text = pytest_markdown([_entry(1)], worker="gw0")
    assert text.startswith("### AgentProbe tests (gw0): 1 failed\n")


def test_skipped_and_non_strict_xpass_are_counted_as_what_they_are():
    entries = [
        _entry(1, "skipped"),
        _entry(2, "skipped"),
        _entry(3, "xpassed"),
        _entry(4, "xfailed"),
    ]
    text = pytest_markdown(entries)
    assert text.startswith(
        "### AgentProbe tests: 2 skipped, 1 expected failure, 1 unexpectedly passed\n"
    )
    assert "What happened" not in text  # nothing failed


def test_gate_failures_are_redacted():
    secret = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"
    entry = _entry(1)
    entry["gate"]["failures"] = [f"assertion failed: api_key={secret}"]
    assert secret not in pytest_markdown([entry])


PARAMETRIZED = """
import pytest

def lookup(q):
    return f"result for {q}"

@pytest.mark.parametrize("customer", ["PRIVATE-alice@corp", "PRIVATE-bob"])
def test_case(probe, customer):
    tools = probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1, with_="timeout")
    def agent(q):
        try:
            return tools["lookup"](q)
        except Exception:
            return f"no luck for {q.upper()}"  # the value again, in capitals
    probe.run(agent, f"order for {customer}").assert_answer_contains(f"done {customer}")

@pytest.mark.parametrize("customer", ["Jane Doe, 12 Elm St"])
def test_gate(probe, customer):
    # The check fails but the test carries on, so the gate reports it (quoting the
    # expected text, which holds the value) in the Gate column.
    # The answer repeats only the name, in capitals ("JANE DOE").
    result = probe.run(lambda q: f"answered {customer.split(',')[0].upper()}", "where?")
    try:
        result.assert_answer_contains(f"done {customer}")
    except AssertionError:
        pass

@pytest.mark.parametrize("n", [1])
def test_short_value(probe, n):
    probe.wrap({"lookup": lookup})
    probe.run(lambda q: f"value {n}", "q").assert_answer_contains("never")
"""


def test_the_job_page_never_shows_a_parameter_value(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytester.makepyfile(PARAMETRIZED)
    path = pytester.path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(path))
    pytester.runpytest().assert_outcomes(failed=4)
    text = path.read_text()
    lowered = text.lower()
    assert "private" not in lowered and "alice" not in lowered and "bob" not in lowered
    assert "jane" not in lowered and "elm" not in lowered  # nor in the Gate column
    plain = text.replace("\\", "")  # Markdown escapes removed
    assert "test_case[customer#0]" in plain and "test_case[customer#1]" in plain
    assert "done &lt;customer&gt;" in plain  # the check still says what it wanted
    # A value too short to replace reliably hides that test's narrative instead.
    assert "test_short_value[n#0]" in plain and "not shown: this test's parameter" in plain
