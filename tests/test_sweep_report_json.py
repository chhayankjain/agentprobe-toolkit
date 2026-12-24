"""SweepReport.to_dict(), save() and load(): a sweep as JSON, for CI artifacts and comparisons."""

from __future__ import annotations

import json
import re
from importlib.resources import files
from pathlib import Path

import pytest

pytest.importorskip("langgraph")

from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import (  # noqa: E402
    SWEEP_SCHEMA_VERSION,
    ScenarioResult,
    SweepReport,
    sweep,
)
from tests.test_sweep import naive_agent  # noqa: E402

SECRET = "sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6"


@pytest.fixture(scope="module")
def report() -> SweepReport:
    return sweep(naive_agent, "Where is order 42?")


def _schema() -> dict:
    path = files("agentprobe").joinpath(f"schemas/sweep-{SWEEP_SCHEMA_VERSION}.json")
    return json.loads(path.read_text())


def test_the_dict_is_json_safe_and_matches_the_report(report):
    data = json.loads(json.dumps(report.to_dict()))
    assert data["schema_version"] == SWEEP_SCHEMA_VERSION
    assert data["tools"] == report.tools
    assert data["ok"] is report.ok and data["complete"] is report.complete
    assert [r["name"] for r in data["results"]] == [r.name for r in report.results]
    assert sum(data["counts"].values()) == len(report.results)
    assert data["counts"]["fail"] == len(report.failures) > 0


def test_the_agents_raw_answer_is_never_written(report):
    assert all(r.answer is not None for r in report.results if r.status == "pass")
    assert all("answer" not in r for r in report.to_dict()["results"])


def test_save_and_load_round_trip(report, tmp_path: Path):
    path = tmp_path / "sweep.json"
    report.save(path)
    loaded = SweepReport.load(path)
    assert loaded.table() == report.table()
    assert loaded.to_dict() == report.to_dict()
    assert [r.answer for r in loaded.results] == [None] * len(report.results)


def test_text_is_redacted_in_the_dict():
    report = SweepReport(
        tools=["search"],
        results=[
            ScenarioResult(
                name="search raises an error",
                status="fail",
                detail=f"the user got the tool's raw error: key {SECRET}",
                error=f"RuntimeError: Authorization: Bearer {SECRET}",
                kind="tool_fault",
                tool="search",
                causes=["raw_error"],
            )
        ],
        notes=[f"api_key={SECRET}"],
    )
    assert SECRET not in json.dumps(report.to_dict())


def test_a_later_1x_report_loads_and_other_versions_are_refused(report):
    later = {**report.to_dict(), "schema_version": "1.3", "added_later": True}
    later["results"] = [{**r, "added_later": 1} for r in later["results"]]
    assert SweepReport.from_dict(later).table() == report.table()
    for version in ("2.0", "1", None):
        with pytest.raises(ProbeError, match="not an AgentProbe sweep report"):
            SweepReport.from_dict({**report.to_dict(), "schema_version": version})
    broken = {k: v for k, v in report.to_dict().items() if k != "results"}
    with pytest.raises(ProbeError, match="malformed AgentProbe sweep report"):
        SweepReport.from_dict(broken)


def test_a_file_that_is_not_json_is_named(tmp_path: Path):
    path = tmp_path / "sweep.json"
    path.write_text("not json")
    with pytest.raises(ProbeError, match="sweep.json: not JSON"):
        SweepReport.load(path)


def test_the_published_schema_ships_for_this_version():
    pattern = _schema()["properties"]["schema_version"]["pattern"]
    assert re.fullmatch(pattern, SWEEP_SCHEMA_VERSION)


def test_the_report_validates_against_the_published_schema(report):
    jsonschema = pytest.importorskip("jsonschema")
    data = json.loads(json.dumps(report.to_dict()))
    jsonschema.validate(data, _schema())
    later = {**data, "schema_version": "1.4", "added_later": True}
    later["results"][0] = {**later["results"][0], "status": "a later status"}
    jsonschema.validate(later, _schema())  # 1.x only adds fields and values
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({**data, "schema_version": "2.0"}, _schema())


def test_the_docs_site_serves_the_same_schema():
    docs = Path(__file__).resolve().parents[1] / "docs" / "schemas"
    packaged = files("agentprobe").joinpath(f"schemas/sweep-{SWEEP_SCHEMA_VERSION}.json")
    assert (docs / f"sweep-{SWEEP_SCHEMA_VERSION}.json").read_text() == packaged.read_text()


def test_a_cause_from_a_later_version_is_shown_not_a_crash(report):
    data = report.to_dict()
    data["schema_version"] = "1.2"
    failing = next(r for r in data["results"] if r["status"] == "fail")
    failing["causes"] = ["a_cause_added_later"]
    loaded = SweepReport.from_dict(data)
    assert "Problem 'a_cause_added_later'" in str(loaded)


def test_a_status_from_a_later_version_is_never_read_as_passing(report):
    data = report.to_dict()
    data["schema_version"] = "1.2"
    for r in data["results"]:
        r["status"] = "a_status_added_later"
    loaded = SweepReport.from_dict(data)
    assert not loaded.ok and all(r.status == "fail" for r in loaded.results)
    assert "status 'a_status_added_later'" in loaded.results[0].detail
    with pytest.raises(AssertionError):
        loaded.assert_ok()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model_calls", "many"),
        ("model_calls", True),
        ("model_calls", -1),
        ("status", None),
        ("causes", "tool_failure"),
        ("causes", [1]),
        ("tool", 3),
        ("name", ["x"]),
    ],
)
def test_a_field_of_the_wrong_type_is_rejected(report, field, value):
    data = report.to_dict()
    data["results"][0][field] = value
    with pytest.raises(ProbeError, match=rf"results\[0\]\.{field} should be"):
        SweepReport.from_dict(data)


@pytest.mark.parametrize(("field", "value"), [("tools", "search"), ("results", {}), ("notes", [1])])
def test_a_report_field_of_the_wrong_type_is_rejected(report, field, value):
    with pytest.raises(ProbeError, match=rf"report\.{field} should be"):
        SweepReport.from_dict({**report.to_dict(), field: value})


def test_a_result_missing_a_field_is_rejected(report):
    data = report.to_dict()
    del data["results"][0]["kind"]
    with pytest.raises(ProbeError, match=r"results\[0\] has no 'kind'"):
        SweepReport.from_dict(data)
