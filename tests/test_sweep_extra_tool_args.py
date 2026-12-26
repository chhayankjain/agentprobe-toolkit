"""sweep(extra_tool_args=): schemas with a field the app adds and removes before the call (#288)."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("langchain_core")

from agentprobe._intercept import _arguments_fit, extra_schema_fields  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests import _extra_args_app as app  # noqa: E402

REGISTRY = ["tests._extra_args_app:TOOLS"]


@pytest.fixture(autouse=True)
def _clean() -> Any:
    app.REAL_RUNS.clear()
    yield
    assert app.REAL_RUNS == [], "the real tool ran"


def _rows(report: Any, kind: str) -> list[Any]:
    return [r for r in report.results if r.kind == kind]


def test_without_the_option_the_tools_are_untested_and_the_fix_is_named() -> None:
    report = sweep(app.chat, "Where is order 42?", tools_from=REGISTRY)
    (normal,) = _rows(report, "normal_call")
    assert normal.status == "untested"
    assert "has 'thought' besides the function's own parameters" in normal.detail
    assert "extra_tool_args=['thought']" in normal.detail
    with pytest.raises(AssertionError):
        report.assert_ok()


def test_with_the_option_every_tool_scenario_runs() -> None:
    report = sweep(app.chat, "Where is order 42?", tools_from=REGISTRY, extra_tool_args=["thought"])
    statuses = {r.name: r.status for r in report.results}
    assert "untested" not in statuses.values(), report.table()
    assert statuses["lookup_order: normal call"] == "pass"
    assert statuses["lookup_order raises an error"] == "pass"
    assert _rows(report, "batch")[0].status == "pass"  # told apart without the stripped field
    report.assert_ok()


def test_a_different_extra_name_does_not_match() -> None:
    report = sweep(
        app.chat_reasoning, "Where is order 42?", tools_from=REGISTRY, extra_tool_args=["thought"]
    )
    (normal,) = _rows(report, "normal_call")
    assert normal.status == "untested"
    assert "extra_tool_args=['reasoning']" in normal.detail


@pytest.mark.parametrize("bad", ["thought", [""], [3], [None]])
def test_bad_values_are_rejected(bad: Any) -> None:
    with pytest.raises(ProbeError, match="extra_tool_args takes a list of argument names"):
        sweep(app.chat, "q", tools_from=REGISTRY, extra_tool_args=bad)


def _params(*names: str) -> dict[str, Any]:
    return {"type": "object", "properties": {n: {"type": "string"} for n in names}}


def lookup(order_id: str) -> str:
    return order_id


def lookup_with_thought(order_id: str, thought: str) -> str:
    return order_id


def lookup_any(**kwargs: Any) -> str:
    return ""


def test_arguments_fit_leaves_out_only_declared_fields_the_function_does_not_take() -> None:
    extra = frozenset({"thought"})
    assert not _arguments_fit(lookup, _params("order_id", "thought"))
    assert _arguments_fit(lookup, _params("order_id", "thought"), extra)
    assert _arguments_fit(lookup, _params("order_id"), extra)  # declared, not required
    assert not _arguments_fit(lookup, _params("thought"), extra)  # its own parameter is missing
    assert not _arguments_fit(lookup, _params("order_id", "thought", "other"), extra)
    # A name the function takes itself is compared as usual.
    assert not _arguments_fit(lookup_with_thought, _params("order_id"), extra)
    assert _arguments_fit(lookup_with_thought, _params("order_id", "thought"), extra)
    assert not _arguments_fit(lookup_any, _params("order_id", "thought"), extra)


def test_extra_schema_fields() -> None:
    assert extra_schema_fields(lookup, _params("order_id", "thought")) == ["thought"]
    assert extra_schema_fields(lookup, _params("thought")) == []  # not a superset
    assert extra_schema_fields(lookup_any, _params("order_id", "thought")) == []
    assert extra_schema_fields(lookup, None) == []


def test_a_name_no_schema_has_is_noted() -> None:
    report = sweep(
        app.chat,
        "Where is order 42?",
        tools_from=REGISTRY,
        extra_tool_args=["thought", "thougth"],
        include=["normal_call"],
    )
    notes = " ".join(report.notes)
    assert "extra_tool_args names 'thougth'" in notes and "'thought'" not in notes
    assert "spelling" in str(report)


def test_every_declared_name_in_a_schema_adds_no_note() -> None:
    report = sweep(
        app.chat,
        "Where is order 42?",
        tools_from=REGISTRY,
        extra_tool_args=["thought"],
        include=["normal_call"],
    )
    assert not any("extra_tool_args" in n for n in report.notes)
