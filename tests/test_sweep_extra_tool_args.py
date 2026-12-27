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


def _broken_chat(question: str, *, hide_errors: bool, first_call_only: bool) -> str:
    """app.chat's loop with a broken dispatcher: it drops a failed call's result, so the
    model never hears of the error, or runs only the first of several calls in one reply."""
    from langchain_core.messages import HumanMessage, ToolMessage

    from tests.test_intercept import ProviderModel

    model = ProviderModel().bind_tools([app._schema("thought")])
    messages: list = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content) or "Sorry, no answer."
        calls = reply.tool_calls[:1] if first_call_only else reply.tool_calls
        for c in calls:
            args = {k: v for k, v in c["args"].items() if k != "thought"}
            try:
                out = app._me.TOOLS[c["name"]](**args)
            except Exception as exc:  # noqa: BLE001
                if hide_errors:
                    continue  # the failed call's result never reaches the model
                out = f"error: {type(exc).__name__}"
            messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
    return "Sorry, too many steps."


@pytest.mark.parametrize(
    ("broken", "kind", "row", "expected"),
    [
        # Drops a failed call's result: the model never hears of the error.
        (
            {"hide_errors": True, "first_call_only": False},
            "tool_fault",
            "lookup_order raises an error",
            {"warn"},
        ),
        # Handles errors (as app.chat does), but drops the second of two calls.
        ({"hide_errors": False, "first_call_only": True}, "batch", None, {"untested"}),
    ],
)
def test_a_broken_dispatcher_does_not_pass(
    broken: dict, kind: str, row: str | None, expected: set
) -> None:
    # The controls for the test above: the same app with a dispatcher that loses a fault or
    # a call. With the option on, the sweep still reaches these rows and doesn't pass them.
    report = sweep(
        lambda q: _broken_chat(q, **broken),
        "Where is order 42?",
        tools_from=REGISTRY,
        extra_tool_args=["thought"],
    )
    rows = [r for r in _rows(report, kind) if row is None or r.name == row]
    assert rows and all(r.status in expected for r in rows), report.table()


def test_a_copied_registry_cannot_authorize_an_unstubbed_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app, "COPY", app.TOOLS.copy(), raising=False)
    copy = "tests._extra_args_app:COPY"
    with pytest.raises(ProbeError, match="both contain a callable"):
        sweep(app.chat, "q", tools_from=[copy], extra_tool_args=["thought"])
    report = sweep(app.chat, "q", tools_from=[copy, *REGISTRY], extra_tool_args=["thought"])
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


def test_an_optional_declared_field_is_filled_in_scripted_calls() -> None:
    app.SEEN_EXTRA.clear()
    report = sweep(
        app.chat_optional,
        "Where is order 42?",
        tools_from=REGISTRY,
        extra_tool_args=["thought"],
        include=["normal_call"],
    )
    (normal,) = _rows(report, "normal_call")
    assert normal.status == "pass", report.table()
    assert app.SEEN_EXTRA and all(isinstance(v, str) for v in app.SEEN_EXTRA), app.SEEN_EXTRA


def test_a_declared_name_the_tool_takes_still_varies_the_batch() -> None:
    # note(thought) takes the field itself, so it's compared as usual, and the two-call
    # batch can vary it and tell the two calls apart by it.
    report = sweep(
        app.chat_takes_thought,
        "Note this",
        tools_from=["tests._extra_args_app:NOTE_TOOLS"],
        extra_tool_args=["thought"],
        include=["batch"],
    )
    (batch,) = _rows(report, "batch")
    assert batch.status == "pass", report.table()
