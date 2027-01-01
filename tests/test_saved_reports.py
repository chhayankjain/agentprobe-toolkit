"""Reports saved by earlier releases still work with this code.

``tests/compat/reports/<version>/`` holds what each release wrote
(``.github/scripts/freeze_reports.py``, run after the release with the released
package): a result's ``to_dict()``, a ``--agentprobe-report`` file and, from 1.11, sweep
reports. Within 1.x the layouts only add fields, so every saved version must still match
today's schemas, and saved sweep reports must load, summarize and compare: CI compares a
PR's sweep with the base branch's, and the base may have been saved by an older release.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentprobe.__main__ import main as cli
from agentprobe.sweep import SWEEP_SCHEMA_VERSION, SweepReport
from agentprobe.testing import SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[1]
SAVED = Path(__file__).parent / "compat" / "reports"
VERSIONS = sorted(
    (p for p in SAVED.iterdir() if p.is_dir()),
    key=lambda p: tuple(int(x) for x in p.name.split(".")),
)
SWEEPS = [v for v in VERSIONS if (v / "sweep").is_dir()]


def _schema(name: str) -> dict:
    return json.loads((ROOT / "agentprobe" / "schemas" / name).read_text(encoding="utf-8"))


def _validate(data: object, schema: dict) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(data, schema)


def test_every_release_since_1_10_1_is_saved():
    assert VERSIONS and VERSIONS[0].name == "1.10.1"


@pytest.mark.parametrize("version", VERSIONS, ids=lambda p: p.name)
def test_a_saved_result_matches_todays_schema(version):
    _validate(
        json.loads((version / "result.json").read_text(encoding="utf-8")),
        _schema(f"result-{SCHEMA_VERSION}.json"),
    )


@pytest.mark.parametrize("version", VERSIONS, ids=lambda p: p.name)
def test_a_saved_pytest_report_matches_todays_layout(version):
    report = json.loads((version / "plugin-report.json").read_text(encoding="utf-8"))
    assert report["schema_version"].split(".")[0] == "1"
    assert report["agentprobe_version"] == version.name
    schema = _schema(f"result-{SCHEMA_VERSION}.json")
    for test in report["tests"]:
        assert {"test", "outcome", "phases", "gate", "results"} <= set(test)
        for result in test["results"]:
            _validate(result, schema)


@pytest.mark.parametrize("version", SWEEPS, ids=lambda p: p.name)
def test_saved_sweep_reports_load_and_summarize(version, capsys, monkeypatch):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    folder = version / "sweep"
    schema = _schema(f"sweep-{SWEEP_SCHEMA_VERSION}.json")
    for path in sorted(folder.glob("*.json")):
        _validate(json.loads(path.read_text(encoding="utf-8")), schema)
        report = SweepReport.load(path)
        assert report.results and report.table()
    assert cli(["summary", str(folder)]) == 0
    assert cli(["compare", str(folder), str(folder)]) == 0
    assert "no change" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("version", SWEEPS, ids=lambda p: p.name)
def test_this_code_compares_cleanly_with_a_saved_sweep(version, tmp_path, capsys):
    """The same apps swept with this code: nothing newly fails against what the release
    saved. A failure here means upgrading would fail users' CI comparisons; if the change
    is intended, say so in the changelog and update this release's expectations."""
    pytest.importorskip("openai.resources.chat.completions")
    script = ROOT / ".github" / "scripts" / "freeze_reports.py"
    if not script.is_file():
        pytest.skip("the apps live in .github/scripts, which an sdist doesn't have")
    spec = importlib.util.spec_from_file_location("freeze_reports", script)
    assert spec is not None and spec.loader is not None
    freeze = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(freeze)
    head = tmp_path / "head"
    head.mkdir()
    (tmp_path / "frozen_sweep.py").write_text(freeze.SWEEP_APP, encoding="utf-8")
    env = {
        **os.environ,
        "AGENTPROBE_REPORT_DIR": str(head),
        "AGENTPROBE_REPORT_KEY": freeze.REPORT_KEY,
        "PYTHONPATH": os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    env.pop("GITHUB_STEP_SUMMARY", None)
    subprocess.run(
        [sys.executable, "frozen_sweep.py"], cwd=tmp_path, check=True, env=env, timeout=120
    )
    assert len(list(head.glob("*.json"))) == 2
    code = cli(["compare", str(version / "sweep"), str(head)])
    assert code == 0, capsys.readouterr().out


def _release(text: str) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(".")[:3])


@pytest.mark.parametrize("version", SWEEPS, ids=lambda p: p.name)
def test_each_new_kind_records_the_release_that_shipped_it(version):
    """``sweep._KIND_ADDED_IN`` must name the release a kind first shipped in: a release
    before it never saved that kind, and one from it on lists it among the kinds it
    supports (a row isn't enough: a kind can be opt-in, or only for MCP tools). A wrong
    release would hide real failures in ``compare``."""
    from agentprobe.sweep import _KIND_ADDED_IN

    saved = [
        json.loads(path.read_text(encoding="utf-8")) for path in (version / "sweep").glob("*.json")
    ]
    kinds = {r["kind"] for report in saved for r in report["results"]}
    for report in saved:  # the list is saved from 1.12 on
        kinds |= set(report.get("supported_kinds", ()))
    for kind, added in _KIND_ADDED_IN.items():
        if _release(version.name) < _release(added):
            assert kind not in kinds, f"{version.name} saved {kind!r}, added in {added}?"
        else:
            assert kind in kinds, f"{version.name} didn't save {kind!r}, said to ship in {added}"


def test_each_new_kind_ships_in_this_release_or_a_later_one():
    from agentprobe import __version__
    from agentprobe.sweep import _KIND_ADDED_IN

    for kind, added in _KIND_ADDED_IN.items():
        assert _release(added) >= _release(__version__) or any(v.name == added for v in SWEEPS), (
            f"{kind!r} is said to ship in {added}, before this version ({__version__})"
        )
