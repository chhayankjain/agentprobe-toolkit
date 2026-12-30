"""AGENTPROBE_REPORT_DIR saves every sweep's report, and ``python -m agentprobe summary``."""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import pytest

pytest_plugins = ["pytester"]

pytest.importorskip("langgraph")

from agentprobe.__main__ import main as cli  # noqa: E402
from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import SweepReport, _save_in, sweep  # noqa: E402
from tests.test_sweep import naive_agent  # noqa: E402


def test_nothing_is_saved_without_the_variable(monkeypatch, tmp_path: Path):
    monkeypatch.delenv("AGENTPROBE_REPORT_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
    assert list(tmp_path.iterdir()) == []


PRIVATE = "jane.doe-4111-1111-1111-1111"  # a private value no redaction pattern knows

SWEEP_TESTS = f"""
import pytest

from agentprobe.sweep import sweep
from tests.test_sweep import naive_agent


@pytest.mark.parametrize("customer", ["{PRIVATE}", "someone-else"])
def test_chat(customer):
    sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
    sweep(naive_agent, "Where is order 43?", include=["tool_fault"])
"""


def _run_sweeps(pytester: pytest.Pytester, folder: Path) -> list[Path]:
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(test_private=SWEEP_TESTS)
    pytester.runpytest_subprocess(f"--rootdir={pytester.path}").assert_outcomes(passed=2)
    return sorted(folder.iterdir())


@pytest.fixture
def report_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    folder = tmp_path / "reports"
    monkeypatch.setenv("AGENTPROBE_REPORT_DIR", str(folder))
    # The inner pytest runs in its own directory: import this checkout, not another copy.
    root = str(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([root, os.environ.get("PYTHONPATH", "")]))
    return folder


def test_no_parameter_value_reaches_a_report_or_its_name(pytester, report_dir: Path):
    files = _run_sweeps(pytester, report_dir)
    assert len(files) == 4  # two tests, two sweeps each
    assert all(re.fullmatch(r"p[0-9a-f]{15}(-2)?\.json", f.name) for f in files)  # no key
    labels = set()
    for f in files:
        text = f.read_text()
        assert PRIVATE not in f.name and PRIVATE not in text and "someone-else" not in text
        labels.add(SweepReport.load(f).label)
    assert labels == {
        "test_private.py::test_chat[customer#0]",
        "test_private.py::test_chat[customer#1]",
    }


def test_the_same_test_gets_the_same_names_in_every_run(pytester, report_dir: Path, monkeypatch):
    first = [f.name for f in _run_sweeps(pytester, report_dir)]
    second_dir = report_dir.parent / "again"
    monkeypatch.setenv("AGENTPROBE_REPORT_DIR", str(second_dir))
    assert [f.name for f in _run_sweeps(pytester, second_dir)] == first


def test_outside_the_plugin_parameters_are_dropped(monkeypatch, tmp_path: Path):
    monkeypatch.setitem(sys.modules, "agentprobe.pytest_plugin", None)
    monkeypatch.setenv("PYTEST_CURRENT_TEST", f"tests/test_chat.py::test_chat[{PRIVATE}] (call)")
    report = sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
    path = _save_in(report, str(tmp_path))
    assert report.label == "tests/test_chat.py::test_chat"
    assert PRIVATE not in path.read_text()


def test_an_existing_report_is_never_overwritten(monkeypatch, tmp_path: Path):
    report = sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
    first = _save_in(report, str(tmp_path))
    first.write_text("written by another worker")
    second = _save_in(report, str(tmp_path))
    assert second.name.endswith("-2.json")
    assert first.read_text() == "written by another worker"


def test_an_unwritable_folder_is_a_clear_error(monkeypatch, tmp_path: Path):
    blocker = tmp_path / "file"
    blocker.write_text("")
    monkeypatch.setenv("AGENTPROBE_REPORT_DIR", str(blocker / "reports"))
    with pytest.raises(ProbeError, match="AGENTPROBE_REPORT_DIR: can't save the report"):
        sweep(naive_agent, "Where is order 42?", include=["tool_fault"])


def test_the_summary_command_adds_each_report_to_the_job_page(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("AGENTPROBE_REPORT_DIR", raising=False)
    report = sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
    folder = tmp_path / "reports"
    folder.mkdir()
    report.label = "tests/test_chat.py::test_chat"
    report.save(folder / "a.json")
    report.label = "tests/test_support.py::test_support"
    report.save(folder / "b.json")
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert cli(["summary", str(folder)]) == 0
    text = summary.read_text().replace("\\", "")
    assert "### AgentProbe sweep: tests/test_chat.py::test_chat: " in text
    assert "### AgentProbe sweep: tests/test_support.py::test_support: " in text
    assert (
        "### AgentProbe sweep: tests/test_chat.py::test_chat: "
        in capsys.readouterr().out.replace("\\", "")
    )
    assert cli(["summary"]) == 2
    assert cli(["summary", str(tmp_path / "missing.json")]) == 2


def test_with_a_key_a_case_keeps_its_identity_when_cases_are_reordered(monkeypatch):
    from agentprobe.sweep import _test_id

    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    a = _test_id("t.py::test[case#0]", f"t.py::test[{PRIVATE}]")
    b = _test_id("t.py::test[case#1]", "t.py::test[other]")
    assert a == _test_id("t.py::test[case#1]", f"t.py::test[{PRIVATE}]")  # moved, same case
    assert a != b and len(a) == 32 and PRIVATE not in a
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "another job's key")
    assert _test_id("t.py::test[case#0]", f"t.py::test[{PRIVATE}]") != a


def test_without_a_key_only_unparametrized_tests_get_an_identity(monkeypatch):
    from agentprobe.sweep import _test_id

    monkeypatch.delenv("AGENTPROBE_REPORT_KEY", raising=False)
    assert len(_test_id("t.py::test_plain", "t.py::test_plain")) == 32
    assert _test_id("t.py::test[case#0]", f"t.py::test[{PRIVATE}]") == ""


def test_comparing_unkeyed_parametrized_reports_is_refused(pytester, report_dir: Path, capsys):
    _run_sweeps(pytester, report_dir)
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(report_dir), str(report_dir)])
    assert exc.value.code == 2
    assert "AGENTPROBE_REPORT_KEY" in capsys.readouterr().err


def test_keyed_reports_compare(pytester, report_dir: Path, monkeypatch, capsys):
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    files = _run_sweeps(pytester, report_dir)
    assert all(re.fullmatch(r"[0-9a-f]{16}(-2)?\.json", f.name) for f in files)
    assert cli(["compare", str(report_dir), str(report_dir)]) == 0
    assert PRIVATE not in capsys.readouterr().out


def _scenario(status: str):
    from agentprobe.sweep import ScenarioResult

    return SweepReport(
        tools=["search"],
        results=[
            ScenarioResult("search times out", status, "d", 1, kind="tool_fault", tool="search")
        ],
    )


def _save_run(folder: Path, sweeps, monkeypatch, nodeid="tests/test_chat.py::test_chat"):
    import agentprobe.sweep as sweep_module

    monkeypatch.setattr(sweep_module, "_current_test", lambda: (nodeid.split("[")[0], nodeid))
    for question, status in sweeps:
        _save_in(_scenario(status), str(folder), (question, "{}"))


def test_reordered_sweeps_in_one_test_are_matched_by_identity(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    base, head = tmp_path / "base", tmp_path / "head"
    _save_run(base, [("Where is order 42?", "fail"), ("Refund order 7", "pass")], monkeypatch)
    # Reordered, and the failure moved to the other sweep.
    _save_run(head, [("Refund order 7", "fail"), ("Where is order 42?", "pass")], monkeypatch)
    assert cli(["compare", str(base), str(head)]) == 1
    assert "Newly failing" in capsys.readouterr().out


def test_without_plugin_or_key_a_parametrized_test_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AGENTPROBE_REPORT_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "agentprobe.pytest_plugin", None)
    for folder, statuses in (
        (tmp_path / "base", ("fail", "pass")),
        (tmp_path / "head", ("pass", "fail")),
    ):
        for i, status in enumerate(statuses):
            monkeypatch.setenv(
                "PYTEST_CURRENT_TEST", f"tests/test_chat.py::test_chat[case{i}] (call)"
            )
            _save_in(_scenario(status), str(folder), ("q", "{}"))
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(tmp_path / "base"), str(tmp_path / "head")])
    assert exc.value.code == 2
    assert "can't be matched across runs safely" in capsys.readouterr().err


def test_two_identical_sweeps_in_one_test_are_refused_not_paired_by_order(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    _save_run(tmp_path / "base", [("q", "fail"), ("q", "pass")], monkeypatch)
    _save_run(tmp_path / "head", [("q", "pass"), ("q", "fail")], monkeypatch)
    loaded = [SweepReport.load(f) for f in sorted((tmp_path / "head").iterdir())]
    assert sorted(bool(r.test_id) for r in loaded) == [False, True]
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(tmp_path / "base"), str(tmp_path / "head")])
    assert exc.value.code == 2
    assert "a second sweep with the same question and options" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("nodeid", "parametrized", "shown"),
    [
        ("t.py::test[id::alpha]", True, "t.py::test"),
        ("t.py::Cls::test[x]", True, "t.py::Cls::test"),
        ("t.py::test[a[b]]", True, "t.py::test"),
        ("dir[1]/t.py::test", False, "dir[1]/t.py::test"),
        ("t.py::test", False, "t.py::test"),
    ],
)
def test_parameters_are_found_even_when_an_id_contains_colons(nodeid, parametrized, shown):
    from agentprobe.sweep import _parametrized, _without_params

    assert _parametrized(nodeid) is parametrized
    assert _without_params(nodeid) == shown


def test_ids_with_colons_without_plugin_or_key_are_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("AGENTPROBE_REPORT_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "agentprobe.pytest_plugin", None)
    for folder, case, status in (
        (tmp_path / "base", "id::alpha", "fail"),
        (tmp_path / "head", "id::beta", "pass"),
    ):
        monkeypatch.setenv("PYTEST_CURRENT_TEST", f"tests/test_chat.py::test_chat[{case}] (call)")
        _save_in(_scenario(status), str(folder), ("q", "{}"))
    loaded = SweepReport.load(next((tmp_path / "head").iterdir()))
    assert loaded.test_id == "" and loaded.label == "tests/test_chat.py::test_chat"
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(tmp_path / "base"), str(tmp_path / "head")])
    assert exc.value.code == 2


def test_the_plugin_shows_ids_with_colons_as_positions(pytester, report_dir: Path):
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makepyfile(
        test_colons=f"""
import pytest
from agentprobe.sweep import sweep
from tests.test_sweep import naive_agent

@pytest.mark.parametrize("case", ["{PRIVATE}", "b"], ids=["id::alpha", "id::beta"])
def test_chat(case):
    sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
"""
    )
    pytester.runpytest_subprocess(f"--rootdir={pytester.path}").assert_outcomes(passed=2)
    labels = {SweepReport.load(f).label for f in report_dir.iterdir()}
    assert labels == {"test_colons.py::test_chat[case#0]", "test_colons.py::test_chat[case#1]"}
    assert all(
        "alpha" not in f.read_text() and PRIVATE not in f.read_text() for f in report_dir.iterdir()
    )


SCRIPT = """
import sys
sys.path.insert(0, {root!r})
from agentprobe.sweep import sweep
from tests.test_sweep import naive_agent
sweep(naive_agent, "Where is order 42?", include=["tool_fault"])
sweep(naive_agent, "Where is order 42?", include=["unknown_tool"])
"""


def test_sweeps_run_from_a_script_are_matched_by_folder(tmp_path, monkeypatch, capsys):
    import subprocess

    root = str(Path(__file__).resolve().parents[1])
    script = tmp_path / "tests" / "manual" / "agentprobe_sweep.py"
    script.parent.mkdir(parents=True)
    script.write_text(SCRIPT.format(root=root))
    for run in ("base", "head"):
        env = {**os.environ, "AGENTPROBE_REPORT_DIR": str(tmp_path / run)}
        env.pop("AGENTPROBE_REPORT_KEY", None)  # no key: a script has no parameters
        done = subprocess.run(
            [sys.executable, "tests/manual/agentprobe_sweep.py"],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 0, done.stderr
    reports = [SweepReport.load(f) for f in sorted((tmp_path / "head").iterdir())]
    assert {r.label for r in reports} == {"tests/manual/agentprobe_sweep.py"}
    assert all(r.test_id for r in reports) and len({r.test_id for r in reports}) == 2
    assert cli(["compare", str(tmp_path / "base"), str(tmp_path / "head")]) == 0
    assert str(tmp_path) not in (tmp_path / "head").iterdir().__next__().read_text()


def test_each_unmatched_report_names_its_own_reason(tmp_path, capsys):
    from agentprobe.sweep import ScenarioResult

    for label, name in (("", "a"), ("t.py::test[case#0]", "b"), ("t.py::test", "c")):
        report = SweepReport(
            tools=["s"], results=[ScenarioResult("x", "pass", "d", kind="k")], label=label
        )
        for run in ("base", "head"):
            (tmp_path / run).mkdir(exist_ok=True)
            report.save(tmp_path / run / f"{name}.json")
    with pytest.raises(SystemExit):
        cli(["compare", str(tmp_path / "base"), str(tmp_path / "head")])
    err = capsys.readouterr().err
    assert "saved outside a pytest test or a script" in err
    assert "t.py::test[case#0]: a parametrized test without AGENTPROBE_REPORT_KEY" in err
    assert "t.py::test: a second sweep with the same question and options" in err


def test_an_app_that_scrubs_key_variables_keeps_the_report_key(pytester, report_dir, monkeypatch):
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    pytester.makeini("[pytest]\nasyncio_default_fixture_loop_scope = function\n")
    pytester.makeconftest(
        "import os\n"
        "for k in [k for k in os.environ if k.endswith('_KEY')]:\n"
        "    del os.environ[k]  # the app's own guard\n"
    )
    pytester.makepyfile(test_scrub=SWEEP_TESTS)
    pytester.runpytest_subprocess(f"--rootdir={pytester.path}").assert_outcomes(passed=2)
    reports = [SweepReport.load(f) for f in report_dir.iterdir()]
    assert reports and all(r.test_id for r in reports[:2])


def test_version_prints_the_installed_version(capsys):
    from agentprobe import __version__

    assert cli(["--version"]) == 0
    assert capsys.readouterr().out == f"agentprobe-toolkit {__version__}\n"
    assert cli(["--versoin"]) == 2
    assert "--version" in capsys.readouterr().err


def test_empty_folders_are_named_not_silent(tmp_path, capsys):
    from agentprobe.__main__ import main

    (tmp_path / "base").mkdir()
    (tmp_path / "head").mkdir()
    assert main(["compare", str(tmp_path / "base"), str(tmp_path / "head")]) == 0
    assert "nothing to compare" in capsys.readouterr().out
    assert main(["summary", str(tmp_path / "head")]) == 2
    assert "no reports (*.json)" in capsys.readouterr().err
    assert main(["summary", "-h"]) == 0
    assert "job summary" in capsys.readouterr().out


def test_runs_saved_with_different_keys_are_refused_not_all_gone_and_new(
    tmp_path, monkeypatch, capsys
):
    import agentprobe.sweep as sweep_module

    base, head = tmp_path / "base", tmp_path / "head"
    monkeypatch.setattr(sweep_module, "_report_key", lambda: "k" * 64)
    _save_run(base, [("Where is order 42?", "pass")], monkeypatch)
    monkeypatch.setattr(sweep_module, "_report_key", lambda: "another key")
    _save_run(head, [("Where is order 42?", "pass")], monkeypatch)
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(base), str(head)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "saved under different identities" in err and "AGENTPROBE_REPORT_KEY" in err


def test_a_changed_question_is_a_new_sweep_not_a_key_mismatch(tmp_path, monkeypatch, capsys):
    import agentprobe.sweep as sweep_module

    base, head = tmp_path / "base", tmp_path / "head"
    monkeypatch.setattr(sweep_module, "_report_key", lambda: "k" * 64)
    _save_run(base, [("Where is order 42?", "pass")], monkeypatch)
    _save_run(head, [("Where is order 43?", "fail")], monkeypatch)  # only the question
    assert cli(["compare", str(base), str(head)]) == 1  # the new sweep's failure is new
    out = capsys.readouterr()
    assert "question or options changed" in out.out and "KEY" not in out.err


def test_reports_from_another_version_say_to_make_the_base_again(tmp_path, monkeypatch, capsys):
    """A release that told sweeps apart by fewer options saved the base: its reports don't
    match, though neither the question nor the options changed."""
    import json

    import agentprobe.sweep as sweep_module

    base, head = tmp_path / "base", tmp_path / "head"
    monkeypatch.setattr(sweep_module, "_report_key", lambda: "k" * 64)
    _save_run(base, [("Where is order 42?", "fail")], monkeypatch)
    _save_run(head, [("Where is order 42?", "fail")], monkeypatch)
    (saved,) = base.glob("*.json")
    data = json.loads(saved.read_text(encoding="utf-8"))
    data["agentprobe_version"], data["test_id"] = "1.10.1", "0" * 32
    saved.unlink()
    (base / "old.json").write_text(json.dumps(data), encoding="utf-8")
    assert cli(["compare", str(base), str(head)]) == 1
    out = capsys.readouterr().out
    assert "base: 1.10.1; head: " in out and "make the base reports again" in out
    assert "options changed, so" not in out


def test_reports_record_which_key_made_their_identity(tmp_path, monkeypatch):
    import agentprobe.sweep as sweep_module

    monkeypatch.setattr(sweep_module, "_report_key", lambda: "k" * 64)
    _save_run(tmp_path, [("Where is order 42?", "pass")], monkeypatch)
    (saved,) = tmp_path.glob("*.json")
    report = SweepReport.load(saved)
    assert len(report.key_id) == 12 and "k" * 8 not in saved.read_text()


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ({"timeout": 10}, {"timeout": 20}),
        ({"session": "thread_id"}, {"session": ""}),
        ({"slow_tool": {"lookup": 1}}, {"slow_tool": {"lookup": 2}}),
        (
            {"tools_catch_errors": {"lookup": {"timeout": "busy"}}},
            {"tools_catch_errors": {"lookup": {"timeout": PRIVATE}}},
        ),
        ({"overrides": {"lookup": {"ids": [1, 2]}}}, {"overrides": {"lookup": {"ids": [2, 1]}}}),
    ],
)
def test_changed_setting_cannot_inherit_a_failure(tmp_path, monkeypatch, before, after):
    from agentprobe.sweep import _sweep_signature

    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    for folder, settings in (("base", before), ("head", after)):
        path = _save_in(_scenario("fail"), str(tmp_path / folder), _sweep_signature("q", settings))
        assert PRIVATE not in path.read_text()
    assert cli(["compare", str(tmp_path / "base"), str(tmp_path / "head")]) == 1


def test_override_values_distinguish_real_sweeps_without_recording_inputs(report_dir, monkeypatch):
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    for value in ("42", PRIVATE):
        sweep(
            naive_agent,
            "q",
            tools=["order_status"],
            include=["tool_fault"],
            overrides={"order_status": {"order_id": value}},
        )
    files = list(report_dir.iterdir())
    assert all(PRIVATE not in f.name and PRIVATE not in f.read_text() for f in files)
    ids = {SweepReport.load(f).test_id for f in files}
    assert len(ids) == 2 and "" not in ids


def test_identity_ignores_nested_mapping_order(monkeypatch):
    from agentprobe.sweep import _sweep_signature

    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)

    def signature(value):
        return _sweep_signature("q", {"overrides": {"lookup": value}})

    assert signature({"a": 1, "b": 2}) == signature({"b": 2, "a": 1})


@pytest.mark.parametrize("key,value", [("", PRIVATE), ("k", object())])
def test_unmatchable_override_is_saved_but_never_paired(tmp_path, monkeypatch, key, value):
    import agentprobe.sweep as mod

    monkeypatch.setattr(mod, "_report_key", lambda: key)
    monkeypatch.setattr(mod, "_current_test", lambda: ("test_chat", "test_chat"))
    signature = mod._sweep_signature("q", {"overrides": {"lookup": {"arg": value}}})
    path = _save_in(_scenario("fail"), str(tmp_path), signature)
    assert not SweepReport.load(path).test_id
    assert PRIVATE not in path.read_text()
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(tmp_path), str(tmp_path)])
    assert exc.value.code == 2


def test_saved_ids_normalize_timeout_without_merging_different_limits(tmp_path):
    from agentprobe.sweep import _sweep_signature

    def saved_id(folder, **settings):
        path = _save_in(_scenario("fail"), str(tmp_path / folder), _sweep_signature("q", settings))
        return SweepReport.load(path).test_id

    default = saved_id("implicit")
    short = saved_id("short", timeout=30)
    assert default and short and default != short
    assert default == saved_id("integer", timeout=120) == saved_id("float", timeout=120.0)
    assert short == saved_id("short_float", timeout=30.0)


@pytest.mark.parametrize(
    ("implicit", "explicit", "different"),
    [
        ({}, {"session": None}, {"session": ""}),
        ({}, {"slow_tool": None}, {"slow_tool": 1}),
        ({"slow_tool": 1}, {"slow_tool": 1.0}, {"slow_tool": 1.5}),
        (
            {"slow_tool": {"lookup": 1}},
            {"slow_tool": {"lookup": 1.0}},
            {"slow_tool": {"lookup": 1.5}},
        ),
    ],
)
def test_equivalent_sweep_options_share_saved_ids(
    tmp_path, monkeypatch, implicit, explicit, different
):
    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    from agentprobe.sweep import _sweep_signature

    def saved_id(folder, settings):
        path = _save_in(_scenario("fail"), str(tmp_path / folder), _sweep_signature("q", settings))
        return SweepReport.load(path).test_id

    original = saved_id("original", implicit)
    assert original and original == saved_id("equivalent", explicit)
    assert original != saved_id("different", different)


class _Unprintable:
    def __str__(self):
        raise RuntimeError("no text form")


@pytest.mark.parametrize("option", ["tools", "include", "output_tools"])
@pytest.mark.parametrize("item", [object(), 1, _Unprintable()], ids=["object", "int", "raises"])
def test_a_list_option_with_a_non_string_item_is_saved_but_never_paired(
    tmp_path, monkeypatch, option, item
):
    import agentprobe.sweep as mod

    monkeypatch.setattr(mod, "_current_test", lambda: ("test_chat", "test_chat"))
    signature = mod._sweep_signature("q", {option: ["lookup", item]})
    path = _save_in(_scenario("fail"), str(tmp_path), signature)
    assert not SweepReport.load(path).test_id
    with pytest.raises(SystemExit) as exc:
        cli(["compare", str(tmp_path), str(tmp_path)])
    assert exc.value.code == 2


def test_an_option_that_raises_while_read_does_not_lose_the_report(tmp_path, monkeypatch):
    import agentprobe.sweep as mod

    class Broken(dict):
        def items(self):
            raise RuntimeError("unreadable")

    monkeypatch.setenv("AGENTPROBE_REPORT_KEY", "k" * 64)
    signature = mod._sweep_signature("q", {"overrides": Broken(lookup={"id": 1})})
    path = _save_in(_scenario("fail"), str(tmp_path), signature)
    assert not SweepReport.load(path).test_id


def test_the_order_of_a_list_option_does_not_matter():
    from agentprobe.sweep import _sweep_signature

    assert _sweep_signature("q", {"tools": ["a", "b"]}) == _sweep_signature(
        "q", {"tools": ("b", "a")}
    )


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_new_sweep_reports_are_private_by_default(tmp_path):
    import stat

    report = SweepReport(tools=[])
    direct = tmp_path / "direct.json"
    old = os.umask(0o022)
    try:
        report.save(direct)
        saved = _save_in(report, str(tmp_path))
    finally:
        os.umask(old)
    for path in (direct, saved):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert SweepReport.load(path).tools == []


def test_failed_sweep_save_preserves_previous_report(tmp_path, monkeypatch):
    path = tmp_path / "old.json"
    path.write_text("previous")

    def no_replace(*args):
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", no_replace)
    with pytest.raises(OSError, match="disk full"):
        SweepReport(tools=[]).save(path)
    assert path.read_text() == "previous"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.skipif(os.name != "posix", reason="POSIX links and pipes")
def test_a_link_is_followed_and_a_pipe_is_written_to(tmp_path):
    import threading

    real, link, pipe = tmp_path / "real.json", tmp_path / "link.json", tmp_path / "pipe"
    link.symlink_to(real)
    SweepReport(tools=["a"]).save(link)
    assert link.is_symlink() and SweepReport.load(real).tools == ["a"]

    os.mkfifo(pipe)
    read: list[str] = []
    reader = threading.Thread(target=lambda: read.append(pipe.read_text()), daemon=True)
    reader.start()
    SweepReport(tools=["b"]).save(pipe)
    reader.join(5)
    assert '"b"' in read[0]


def test_a_report_with_a_long_file_name_is_saved(tmp_path) -> None:
    path = tmp_path / ("a" * 240 + ".json")
    SweepReport(tools=[], results=[]).save(path)
    assert SweepReport.load(path).results == []


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
def test_a_report_can_be_written_to_an_open_pipe() -> None:
    """``report.save("/dev/stdout")`` in ``... | jq``."""
    read, write = os.pipe()
    try:
        SweepReport(tools=[], results=[]).save(f"/dev/fd/{write}")
    finally:
        os.close(write)
    with os.fdopen(read, encoding="utf-8") as f:
        assert json.load(f)["results"] == []


@pytest.mark.skipif(not os.path.isdir("/dev/fd"), reason="needs /dev/fd")
@pytest.mark.parametrize("through_a_link", [False, True])
def test_a_report_for_an_open_file_is_written_to_that_file(tmp_path, through_a_link):
    """``report.save("/dev/stdout")`` in ``... > report.json``: the shell has that file open,
    so replacing it would leave the shell's file, and whoever reads it, without the report."""
    report = tmp_path / "report.json"
    with report.open("w+", encoding="utf-8") as held:
        name = f"/dev/fd/{held.fileno()}"
        if through_a_link:
            link = tmp_path / "out"
            link.symlink_to(name)
            name = str(link)
        SweepReport(tools=["search"], results=[]).save(name)
        held.seek(0)
        assert json.loads(held.read())["tools"] == ["search"]
        assert os.path.samestat(os.fstat(held.fileno()), report.stat())
