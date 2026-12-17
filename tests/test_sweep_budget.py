"""sweep(over_budget="fail") and report.result(): hold an app to its own model-call limit
and check what it told the user, in one AgentProbe test."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep import TOOLS  # noqa: E402

LIMIT_REPLY = "Sorry, I reached my step limit before finishing. Please try again."
_MODEL = ProviderModel().bind_tools(TOOLS)
_BY_NAME = {t.name: t for t in TOOLS}


def limited_agent(limit: int):
    """Stops after *limit* model calls with a clear reply; tool errors go to the model."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(limit):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                try:
                    result = _BY_NAME[call["name"]].invoke(call["args"])
                except Exception as exc:  # noqa: BLE001 - errors go back to the model
                    result = f"error: {exc}"
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return LIMIT_REPLY

    return agent


def test_over_budget_fails_when_asked_to():
    report = sweep(limited_agent(40), "Where is order 42?", include=["stuck"], over_budget="fail")
    result = report.result("stuck")
    assert result.status == "fail" and result.model_calls == 40
    assert "budget 25" in result.detail
    assert "over_budget" in report.causes()
    with pytest.raises(AssertionError, match="goes over the model-call budget"):
        report.assert_ok()


def test_over_budget_is_a_warning_by_default():
    report = sweep(limited_agent(40), "Where is order 42?", include=["stuck"])
    assert report.result("stuck").status == "warn"
    report.assert_ok()


def test_one_sweep_test_checks_the_limit_and_the_reply():
    report = sweep(limited_agent(25), "Where is order 42?", include=["stuck"], over_budget="fail")
    report.assert_ok()
    stuck = report.result("stuck")
    assert stuck.model_calls == 25
    assert "limit" in stuck.answer.lower()
    assert "unexpected error" not in stuck.answer.lower()


def test_answers_are_kept_but_never_printed():
    report = sweep(limited_agent(25), "Where is order 42?", include=["stuck"])
    assert report.result("model keeps calling tools").answer == LIMIT_REPLY
    assert LIMIT_REPLY not in str(report) + report.table() + repr(report)


def test_result_needs_an_unambiguous_key():
    report = sweep(limited_agent(25), "Where is order 42?", include=["tool_fault"])
    with pytest.raises(ProbeError, match="pick one by name"):
        report.result("tool_fault")
    with pytest.raises(ProbeError, match="no scenario named or of kind 'stuck'"):
        report.result("stuck")
    assert report.result("order_status raises an error").kind == "tool_fault"


def test_a_bad_over_budget_raises_before_the_agent_runs():
    calls = []

    def agent(question: str) -> str:
        calls.append(question)
        return "hi"

    with pytest.raises(ProbeError, match='over_budget is "warn" or "fail"'):
        sweep(agent, "hi", over_budget="error")
    assert calls == []


def test_a_follow_up_turn_does_not_replace_the_scenario_answer():
    """With a session, the sweep asks a follow-up question after each scenario; the
    stored answer stays the scenario's own."""
    agent = limited_agent(25)

    def chat(question: str, session_id: str) -> str:
        return agent(question)

    report = sweep(chat, "Where is order 42?", include=["stuck"])
    stuck = report.result("stuck")
    assert stuck.followup is None  # the follow-up was asked and answered
    assert stuck.answer == LIMIT_REPLY
