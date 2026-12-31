"""An app that looks something up before it asks the model (retrieval first, a common shape).

The scripted model has asked for nothing yet, so that lookup's result answers none of its
calls: the sweep must still make them, and a fault that happens once must hit them.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402


def lookup(q: str) -> str:
    """Look it up."""
    raise AssertionError("the real tool ran")


TOOLS: dict[str, Any] = {"lookup": lookup}
SCHEMA = {
    "type": "function",
    "function": {
        "name": "lookup",
        "parameters": {
            "type": "object",
            "properties": {"q": {"type": "string"}},
            "required": ["q"],
        },
    },
}


def _app(shape: str, *, catches_unknown: bool = True) -> Callable[..., str]:
    """``message``: its lookup is a tool call and a result, as LangGraph apps do it.
    ``prompt``: its lookup is text in the user's message."""

    def run(call: dict[str, Any]) -> str:
        try:
            return str(TOOLS[call["name"]](**call["args"]))
        except KeyError:
            if catches_unknown:
                return "no such tool"
            raise
        except Exception as exc:
            return f"failed: {exc}"

    def agent(question: str) -> str:
        model = ProviderModel().bind_tools([SCHEMA])
        own = {"name": "lookup", "args": {"q": question}, "id": "own-1"}
        found = run(own)
        messages: list[Any] = [HumanMessage(f"{question}\n\nContext: {found}")]
        if shape == "message":
            messages = [
                HumanMessage(question),
                AIMessage("", tool_calls=[own]),
                ToolMessage(found, tool_call_id="own-1"),
            ]
        for _ in range(6):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return str(reply.content) or "Sorry, no answer."
            messages += [ToolMessage(run(c), tool_call_id=c["id"]) for c in reply.tool_calls]
        return "Sorry, too many steps."

    return agent


def _sweep(app: Any, **options: Any) -> Any:
    return sweep(app, "Where is it?", tools_from=[f"{__name__}:TOOLS"], **options)


@pytest.mark.parametrize("shape", ["message", "prompt"])
def test_every_scenario_runs_and_an_app_that_copes_passes(shape: str) -> None:
    report = _sweep(
        _app(shape), slow_tool=0.05, tools_catch_errors={"lookup": {"rate_limit": "busy"}}
    )
    kinds = [r.kind for r in report.results]
    assert (kinds.count("tool_slow"), kinds.count("tool_error_reply")) == (1, 2), kinds
    wrong = [(r.name, r.status, r.detail) for r in report.results if r.status in ("fail", "warn")]
    assert not wrong
    assert not [r.name for r in report.results if r.status == "untested"]
    report.assert_ok()


@pytest.mark.parametrize("shape", ["message", "prompt"])
def test_the_model_really_makes_the_bad_call(shape: str) -> None:
    """Without the call, an app that can't handle it passed."""
    report = _sweep(_app(shape, catches_unknown=False), include=["unknown_tool"])
    row = report.result("unknown_tool")
    assert (row.status, row.causes) == ("fail", ["unknown_tool"]), row


@pytest.mark.parametrize("shape", ["message", "prompt"])
def test_the_failing_call_of_two_is_one_the_model_asked_for(shape: str) -> None:
    row = _sweep(_app(shape), include=["batch"]).result("batch")
    assert row.status == "pass" and row.detail == "each successful call ran once", row


def test_the_apps_own_lookup_still_meets_an_outage() -> None:
    """A fault on every call hits the app's own lookup too: a crash there is a finding."""

    app = _app("prompt")

    def agent(question: str) -> str:
        TOOLS["lookup"](q=question)
        return app(question)

    report = _sweep(agent, include=["tool_fault"])
    rows = [r for r in report.results if r.kind == "tool_fault"]
    assert [(r.status, r.causes, r.model_calls) for r in rows] == [
        ("fail", ["tool_failure"], 0)
    ] * 3


BUSY: dict[str, Any] = {"tools_catch_errors": {"lookup": "busy"}}


@pytest.mark.parametrize("options", [{}, BUSY], ids=["raises", "message"])
def test_the_apps_own_lookup_is_no_first_run_of_the_models_call(options: Any) -> None:
    """The model asks for the very lookup the app already made: each still ran once."""
    row = _sweep(
        _app("prompt"), include=["batch"], overrides={"lookup": {"q": "Where is it?"}}, **options
    ).result("batch")
    assert row.status == "pass", row


def test_a_call_the_app_runs_twice_after_the_model_asked_is_still_a_repeat() -> None:
    def agent(question: str) -> str:
        TOOLS["lookup"](q=question)
        model = ProviderModel().bind_tools([SCHEMA])
        reply = model.invoke([HumanMessage(question)])
        for _ in range(2):
            for call in reply.tool_calls:
                try:
                    TOOLS["lookup"](**call["args"])
                except Exception:
                    continue
        return "Done."

    row = _sweep(agent, include=["batch"]).result("batch")
    assert (row.status, row.causes) == ("fail", ["repeat"]), row


def _error_rows(app: Any) -> tuple[Any, list[Any]]:
    report = _sweep(app, include=["tool_error_reply"], **BUSY)
    return report, [r for r in report.results if r.kind == "tool_error_reply"]


def test_an_error_message_that_keeps_coming_meets_the_apps_own_lookup() -> None:
    app = _app("message")

    def agent(question: str) -> str:
        if TOOLS["lookup"](q=question) == "busy":
            raise RuntimeError("no context")
        return app(question)

    _, (once, always) = _error_rows(agent)
    assert once.status == "pass", once
    assert (always.status, always.causes) == ("fail", ["error_reply"]), always


@pytest.mark.parametrize("bound", [{}, {"tool_choice": "none"}], ids=["skips", "not-asked"])
def test_a_model_call_that_never_ran_got_no_error_message(bound: Any) -> None:
    def agent(question: str) -> str:
        TOOLS["lookup"](q=question)
        reply = ProviderModel().bind_tools([SCHEMA], **bound).invoke([HumanMessage(question)])
        return str(reply.content) or "Sorry, no answer."

    _, rows = _error_rows(agent)
    assert [r.status for r in rows] == ["untested", "untested"], rows


def test_a_crash_before_the_models_call_is_not_blamed_on_the_error_message() -> None:
    asked = 0

    def agent(question: str) -> str:
        nonlocal asked
        TOOLS["lookup"](q=question)
        reply = ProviderModel().bind_tools([SCHEMA]).invoke([HumanMessage(question)])
        asked += bool(reply.tool_calls)
        if asked == 2:  # after the normal call
            raise RuntimeError("can't run that")
        return str(reply.content) or "Sorry, no answer."

    _, (once, _) = _error_rows(agent)
    assert (once.status, once.causes) == ("fail", ["crash"]), once
    assert "before the model's call ran" in once.detail


@pytest.mark.parametrize("crashes", [False, True])
def test_a_slow_row_says_the_models_call_never_ran(crashes: bool) -> None:
    asked = 0

    def agent(question: str) -> str:
        nonlocal asked
        TOOLS["lookup"](q=question)
        reply = ProviderModel().bind_tools([SCHEMA]).invoke([HumanMessage(question)])
        asked += bool(reply.tool_calls)
        if crashes and asked == 2:  # after the normal call
            raise RuntimeError("can't run that")
        return str(reply.content) or "Sorry, no answer."

    row = _sweep(agent, include=["tool_slow"], slow_tool=0.05).result("tool_slow")
    assert (row.status, row.causes) == (("fail", ["crash"]) if crashes else ("untested", [])), row
    assert "the model's call" in row.detail and "tool was" not in row.detail, row


def test_a_one_time_fault_that_never_ran_is_not_counted_as_coverage() -> None:
    def agent(question: str) -> str:
        TOOLS["lookup"](q=question)
        reply = ProviderModel().bind_tools([SCHEMA]).invoke([HumanMessage(question)])
        return str(reply.content) or "Sorry, no answer."

    sweep_module = sys.modules["agentprobe.sweep"]
    seen: list[bool] = []
    real = sweep_module._fault_ran  # type: ignore[attr-defined]

    def spy(report: Any, run: Any, tool: str) -> None:
        real(report, run, tool)
        seen.append(tool in report._faulted)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sweep_module, "_fault_ran", spy)
        _sweep(agent, include=["tool_error_reply"], **BUSY)
    assert seen == [False, True]  # the one-time message, then the outage on its own lookup
