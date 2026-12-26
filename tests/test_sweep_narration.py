"""The narration scenario: the model narrates a tool call, then its next turn is empty (#286)."""

from __future__ import annotations

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe.sweep import CAUSES, NARRATION, SCENARIO_KINDS, sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep import TOOLS, by_name  # noqa: E402

NAME = "model narrates a tool call, then returns an empty reply"
_MODEL = ProviderModel().bind_tools(TOOLS)
_BY_NAME = {t.name: t for t in TOOLS}


def _loop(question: str, *, keep_narration: bool, ask_again: bool = False) -> str:
    messages: list = [HumanMessage(question)]
    last_text = ""
    retried = False
    for _ in range(8):
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        if reply.tool_calls:
            last_text = str(reply.content) or last_text
            for c in reply.tool_calls:
                try:
                    out = _BY_NAME[c["name"]].invoke(c["args"])
                except Exception as exc:  # noqa: BLE001
                    out = f"error: {type(exc).__name__}"
                messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
            continue
        text = str(reply.content)
        if text.strip():
            return text
        if ask_again and not retried:
            retried = True
            messages.append(HumanMessage("Please answer."))
            continue
        if keep_narration:
            return last_text  # the bug: the narration becomes the answer
        return "Sorry, I couldn't get an answer. Please try again."
    return "Sorry, that took too many steps."


def narration_bug_agent(question: str) -> str:
    return _loop(question, keep_narration=True)


def fixed_agent(question: str) -> str:
    return _loop(question, keep_narration=False)


def retrying_agent(question: str) -> str:
    return _loop(question, keep_narration=True, ask_again=True)


def test_narration_is_a_scenario_kind() -> None:
    assert "narration" in SCENARIO_KINDS
    assert "narration_as_answer" in CAUSES


def test_narration_shown_as_the_answer_fails() -> None:
    report = sweep(narration_bug_agent, "Where is order 42?", include=["narration"])
    row = by_name(report.results)[NAME]
    assert row.status == "fail", row.detail
    assert row.causes == ["narration_as_answer"]
    assert row.answer == NARRATION
    assert row.tool == "order_status"  # picked by name


def test_an_app_that_sends_its_own_message_passes() -> None:
    report = sweep(fixed_agent, "Where is order 42?", include=["narration"])
    row = by_name(report.results)[NAME]
    assert row.status == "pass", row.detail
    report.assert_ok()


def test_an_app_that_asks_the_model_again_passes() -> None:
    report = sweep(retrying_agent, "Where is order 42?", include=["narration"])
    row = by_name(report.results)[NAME]
    assert row.status == "pass", row.detail
    assert row.answer != NARRATION


def test_no_tools_is_not_applicable() -> None:
    report = sweep(lambda q: ProviderModel().invoke(q).content, "hi")
    assert by_name(report.results)[NAME].status == "n/a"
    # Asked for by name, a scenario that can't apply is reported as not tested.
    targeted = sweep(lambda q: ProviderModel().invoke(q).content, "hi", include=["narration"])
    assert by_name(targeted.results)[NAME].status == "untested"


def test_full_sweep_runs_it_once() -> None:
    report = sweep(fixed_agent, "Where is order 42?")
    assert [r.kind for r in report.results].count("narration") == 1
