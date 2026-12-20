"""The pytest plugin (#69): the ``probe`` fixture, the marker and ``--agentprobe-report``.

Each test runs a small test file in a separate pytest session with ``pytester``,
with the plugin loaded through its installed entry point, as users get it.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from importlib.metadata import entry_points

import pytest

pytest_plugins = ["pytester"]

AGENT = """
import pytest

def lookup(q):
    return f"result for {q}"

def agent(tools):
    def run(question):
        try:
            return tools["lookup"](question)
        except Exception:
            return "lookup is unavailable, please try again later"
    return run
"""


@pytest.fixture(autouse=True)
def _quiet_ini(request: pytest.FixtureRequest) -> None:
    if "pytester" in request.fixturenames:
        pytester = request.getfixturevalue("pytester")
        pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")


def test_registered_as_a_pytest11_entry_point() -> None:
    found = [e for e in entry_points(group="pytest11") if e.name == "agentprobe"]
    assert [e.value for e in found] == ["agentprobe.pytest_plugin"]


def test_fixture_runs_a_fault_test(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
def test_survives_a_timeout(probe):
    tools = probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1, with_="timeout")
    result = probe.run(agent(tools), "order 42")
    result.assert_no_crash()
    result.assert_answer_contains("unavailable")
"""
    )
    pytester.runpytest().assert_outcomes(passed=1)


def test_unexercised_scenario_fails_the_test_not_its_teardown(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
def test_agent_never_calls_the_tool(probe):
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(lambda q: "I guessed", "order 42")
"""
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1, errors=0)
    result.stdout.fnmatch_lines(["*ProbeGateError*", "*not exercised*"])


def test_swallowed_assertion_failure_still_fails_the_test(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
def test_wrong_answer(probe):
    tools = probe.wrap({"lookup": lookup})
    result = probe.run(agent(tools), "order 42")
    try:
        result.assert_answer_contains("confirmed")
    except AssertionError:
        pass  # swallowed, but the failed assertion is recorded: the gate still fails
"""
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1, errors=0)
    result.stdout.fnmatch_lines(["*ProbeGateError*"])


def test_test_failure_is_reported_and_the_gate_is_skipped(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
def test_raises_first(probe):
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)  # never exercised, but the test fails first
    assert 1 == 2, "the test's own failure"
"""
    )
    result = pytester.runpytest()
    result.assert_outcomes(failed=1, errors=0)
    result.stdout.fnmatch_lines(["*the test's own failure*"])
    result.stdout.no_fnmatch_line("*ProbeGateError*")


def test_each_test_gets_a_fresh_probe(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
seen = []

def test_first(probe):
    tools = probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(agent(tools), "order 42")
    seen.append(probe)

def test_second(probe):
    assert probe is not seen[0]
    assert probe.calls == [] and probe.scenarios() == []
    assert not seen[0].active  # the first test's probe was closed
"""
    )
    pytester.runpytest("-p", "no:randomly").assert_outcomes(passed=2)


def test_async_agent(pytester: pytest.Pytester) -> None:
    pytest.importorskip("pytest_asyncio")
    pytester.makepyfile(
        """
import pytest

async def lookup(q):
    return f"result for {q}"

@pytest.mark.asyncio
async def test_async_agent_survives_a_timeout(probe):
    tools = probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1, with_="timeout")

    async def agent(question):
        try:
            return await tools["lookup"](question)
        except TimeoutError:
            return "timed out, try again"

    result = await probe.arun(agent, "order 42")
    result.assert_answer_contains("timed out")
"""
    )
    pytester.runpytest().assert_outcomes(passed=1)


def test_marker_options(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
import pytest

@pytest.mark.agentprobe(enforce=False)
def test_exploring(probe):
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)  # not exercised, but the gate isn't enforced
    probe.run(lambda q: "guess", "order 42")
    assert not probe.gate().passed

@pytest.mark.agentprobe(redact=False)
def test_unredacted(probe):
    tools = probe.wrap({"lookup": lookup})
    result = probe.run(agent(tools), "mail ada@example.com")
    assert "ada@example.com" in str(result.to_dict())

@pytest.mark.agentprobe(False)
def test_positional_option(probe):
    pass
"""
    )
    result = pytester.runpytest()
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*keyword options only*"])


def test_marker_on_a_module(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
import pytest

pytestmark = pytest.mark.agentprobe(enforce=False)

def test_exploring(probe):
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(lambda q: "guess", "order 42")
"""
    )
    pytester.runpytest().assert_outcomes(passed=1)


def test_marker_is_registered(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        """
import pytest

@pytest.mark.agentprobe(enforce=False)
def test_ok(probe):
    pass
"""
    )
    pytester.runpytest("--strict-markers").assert_outcomes(passed=1)


def test_report(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
import pytest

def test_passes(probe):
    tools = probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(agent(tools), "mail ada@example.com").assert_no_crash()

def test_gate_fails(probe):
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(lambda q: "guess", "order 42")

def test_fails(probe):
    assert False

def test_skipped(probe):
    pytest.skip("not today")

def test_without_the_fixture():
    pass
"""
    )
    result = pytester.runpytest("--agentprobe-report=out/agentprobe.json")
    result.assert_outcomes(passed=2, failed=2, skipped=1)
    report = json.loads((pytester.path / "out" / "agentprobe.json").read_text())
    assert report["schema_version"] == "1.0"
    tests = {t["test"].split("::")[1]: t for t in report["tests"]}
    assert set(tests) == {"test_passes", "test_gate_fails", "test_fails", "test_skipped"}
    assert tests["test_passes"]["outcome"] == "passed"
    assert tests["test_passes"]["gate"]["passed"] is True
    assert tests["test_gate_fails"]["outcome"] == "gate_failed"
    assert tests["test_gate_fails"]["gate"]["failures"]
    assert tests["test_fails"] == {
        "test": tests["test_fails"]["test"],
        "outcome": "failed",
        "phases": {"setup": "passed", "call": "failed", "teardown": "passed"},
        "gate": None,
        "results": [],
    }
    assert tests["test_skipped"]["outcome"] == "skipped"
    assert tests["test_skipped"]["phases"]["call"] == "skipped"
    # Results are the probe's own to_dict() reports, redacted by default.
    text = json.dumps(tests["test_passes"]["results"])
    assert tests["test_passes"]["results"][0]["schema_version"]
    assert "ada@example.com" not in text and "[REDACTED:email#" in text


def test_no_report_without_the_option(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_ok(probe):\n    pass\n")
    pytester.runpytest().assert_outcomes(passed=1)
    assert not list(pytester.path.rglob("*.json"))


def test_can_be_disabled(pytester: pytest.Pytester) -> None:
    pytester.makepyfile("def test_uses_it(probe):\n    pass\n")
    result = pytester.runpytest("-p", "no:agentprobe")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*fixture 'probe' not found*"])


def test_a_conftest_fixture_takes_precedence(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(
        """
import pytest

@pytest.fixture
def probe():
    return "mine"
"""
    )
    pytester.makepyfile("def test_mine(probe):\n    assert probe == 'mine'\n")
    pytester.runpytest().assert_outcomes(passed=1)


def test_importing_the_plugin_loads_no_agentprobe_modules(pytester: pytest.Pytester) -> None:
    """Every pytest session imports the plugin; it must stay cheap until used."""
    result = pytester.run(
        sys.executable,
        "-c",
        "import sys, agentprobe.pytest_plugin; "
        "loaded = sorted(m for m in sys.modules if m.startswith('agentprobe')); "
        "print(loaded)",
    )
    assert result.ret == 0
    assert result.outlines[-1] == "['agentprobe', 'agentprobe.pytest_plugin']"


def test_getting_started_fixture_example_runs(pytester: pytest.Pytester) -> None:
    """The fixture example on the getting-started page, with the page's agent."""
    import re
    from pathlib import Path

    page = (Path(__file__).resolve().parents[1] / "docs" / "getting-started.md").read_text()
    agent = re.findall(r"^```python\n(.*?)^```", page, re.S | re.M)[0]
    section = page.split("### Or use the `probe` fixture", 1)[1]
    example = re.search(r"^```py\n(.*?)^```", section, re.S | re.M)
    assert example is not None
    pytester.makepyfile(agent + "\n\n" + example.group(1))
    pytester.runpytest().assert_outcomes(passed=1)


def _report_entries(pytester: pytest.Pytester) -> dict[str, dict]:
    report = json.loads((pytester.path / "agentprobe.json").read_text())
    return {t["test"].split("::")[1]: t for t in report["tests"]}


def test_report_includes_a_test_whose_setup_failed_after_the_probe(
    pytester: pytest.Pytester,
) -> None:
    """A fixture that fails after requesting ``probe``: the body never runs, but
    the probe existed, so the test is in the report as an error."""
    pytester.makepyfile(
        """
import pytest

@pytest.fixture
def broken_service(probe):
    raise RuntimeError("service fixture failed")

def test_never_runs(broken_service):
    pass
"""
    )
    result = pytester.runpytest("--agentprobe-report=agentprobe.json")
    result.assert_outcomes(errors=1)
    entry = _report_entries(pytester)["test_never_runs"]
    assert entry["outcome"] == "error"
    assert entry["phases"] == {"setup": "failed", "teardown": "passed"}
    assert entry["gate"] is None and entry["results"] == []


def test_report_marks_a_teardown_error(pytester: pytest.Pytester) -> None:
    """The body and gate passed, then a fixture raised in teardown: pytest reports
    an error, and so does the report (it said ``passed`` before)."""
    pytester.makepyfile(
        AGENT
        + """
import pytest

@pytest.fixture
def service(probe):
    yield probe
    raise RuntimeError("teardown failed")

def test_body_passes(service):
    tools = service.wrap({"lookup": lookup})
    service.run(agent(tools), "order 42").assert_no_crash()
"""
    )
    result = pytester.runpytest("--agentprobe-report=agentprobe.json")
    result.assert_outcomes(passed=1, errors=1)
    entry = _report_entries(pytester)["test_body_passes"]
    assert entry["outcome"] == "error"
    assert entry["phases"] == {"setup": "passed", "call": "passed", "teardown": "failed"}
    assert entry["gate"]["passed"] is True
    assert len(entry["results"]) == 1


def test_report_outcomes_follow_pytest(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(
        AGENT
        + """
import pytest

@pytest.mark.xfail(reason="known gap")
def test_xfail(probe):
    assert False

@pytest.mark.skip(reason="not today")
def test_skip_marker(probe):
    pass

def test_gate_fails_then_teardown_fails(request, probe):
    request.addfinalizer(lambda: (_ for _ in ()).throw(RuntimeError("cleanup")))
    probe.wrap({"lookup": lookup})
    probe.on("lookup").fail_first(1)
    probe.run(lambda q: "guess", "order 42")
"""
    )
    result = pytester.runpytest("--agentprobe-report=agentprobe.json")
    result.assert_outcomes(xfailed=1, skipped=1, failed=1, errors=1)
    entries = _report_entries(pytester)
    assert entries["test_xfail"]["outcome"] == "xfailed"
    assert entries["test_xfail"]["phases"]["call"] == "xfailed"
    # A skip marker skips setup, so the probe fixture never ran: no entry.
    assert "test_skip_marker" not in entries
    gate_then_teardown = entries["test_gate_fails_then_teardown_fails"]
    assert gate_then_teardown["outcome"] == "gate_failed"  # the first failure wins
    assert gate_then_teardown["phases"]["teardown"] == "failed"


def test_report_teardown_error_wins_over_skip_and_xfail(pytester: pytest.Pytester) -> None:
    """pytest reports an error when teardown fails after a skipped body or a skip
    during setup; so does the report. Under an xfail marker pytest counts the
    teardown failure as xfailed too, and the report follows it."""
    pytester.makepyfile(
        """
import pytest

@pytest.fixture
def service(probe):
    yield probe
    raise RuntimeError("teardown failed")

@pytest.fixture
def skipping_service(probe):
    yield probe
    raise RuntimeError("teardown failed")

def test_skips_in_body(service):
    pytest.skip("not today")

@pytest.mark.xfail(reason="known gap")
def test_xfails(service):
    assert False

@pytest.fixture
def skip_in_setup(probe, request):
    request.addfinalizer(lambda: (_ for _ in ()).throw(RuntimeError("cleanup")))
    pytest.skip("skipped during setup")

def test_skipped_in_setup(skip_in_setup):
    pass
"""
    )
    result = pytester.runpytest("--agentprobe-report=agentprobe.json")
    result.assert_outcomes(skipped=2, xfailed=2, errors=2)
    entries = _report_entries(pytester)
    body = entries["test_skips_in_body"]
    assert body["phases"] == {"setup": "passed", "call": "skipped", "teardown": "failed"}
    assert body["outcome"] == "error"
    xfails = entries["test_xfails"]
    assert xfails["phases"] == {"setup": "passed", "call": "xfailed", "teardown": "xfailed"}
    assert xfails["outcome"] == "xfailed"
    setup = entries["test_skipped_in_setup"]
    assert setup["phases"] == {"setup": "skipped", "teardown": "failed"}
    assert setup["outcome"] == "error"


_ONE_TEST = """
def test_passes(probe):
    probe.run(lambda q: "ok", "q").assert_no_crash()
"""


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_the_report_is_written_owner_only_without_leftovers(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(_ONE_TEST)
    old = os.umask(0o002)  # a permissive umask must not widen the report
    try:
        result = pytester.runpytest("--agentprobe-report=agentprobe.json")
    finally:
        os.umask(old)
    result.assert_outcomes(passed=1)
    report = pytester.path / "agentprobe.json"
    assert stat.S_IMODE(report.stat().st_mode) == 0o600
    assert json.loads(report.read_text())["tests"]
    assert not list(pytester.path.glob(".agentprobe.json.*"))


@pytest.mark.skipif(os.name != "posix", reason="symlinks")
def test_a_planted_temporary_name_is_never_followed(pytester: pytest.Pytester) -> None:
    pytester.makepyfile(_ONE_TEST)
    victim = pytester.path / "victim.txt"
    victim.write_text("untouched")
    # The old writer used a predictable name: .<report>.<pid>.tmp. Plant links for a
    # range of names; the new writer picks a random, exclusive one instead.
    for pid in range(os.getpid(), os.getpid() + 50):
        (pytester.path / f".agentprobe.json.{pid}.tmp").symlink_to(victim)
    pytester.runpytest_inprocess("--agentprobe-report=agentprobe.json").assert_outcomes(passed=1)
    assert victim.read_text() == "untouched"
    assert not (pytester.path / "agentprobe.json").is_symlink()


def test_a_failed_write_keeps_the_previous_report(tmp_path, monkeypatch) -> None:
    from agentprobe import pytest_plugin

    target = tmp_path / "agentprobe.json"
    target.write_text('{"previous": true}\n')

    def broken_replace(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr(pytest_plugin.os, "replace", broken_replace)
    with pytest.raises(OSError, match="disk full"):
        pytest_plugin._write_private(target, '{"new": true}\n')
    assert target.read_text() == '{"previous": true}\n'
    assert [p.name for p in tmp_path.iterdir()] == ["agentprobe.json"]


def test_keys_that_cant_be_sorted_still_produce_a_report() -> None:
    from agentprobe import pytest_plugin

    text = pytest_plugin._dump({"tests": [{"args": {1: "a", "b": 2}}]})
    assert json.loads(text) == {"tests": [{"args": {"1": "a", "b": 2}}]}
