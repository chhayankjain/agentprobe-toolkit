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


def own_message_agent(question: str) -> str:
    """Runs the tool, then answers with its own message without asking the model again."""
    messages: list = [HumanMessage(question)]
    reply = _MODEL.invoke(messages)
    for c in reply.tool_calls:
        _BY_NAME[c["name"]].invoke(c["args"])
    return "Your order is on its way." if reply.tool_calls else str(reply.content)


def test_an_app_that_never_asks_again_is_not_tested_not_passed() -> None:
    report = sweep(own_message_agent, "Where is order 42?", include=["narration"])
    row = by_name(report.results)[NAME]
    assert row.status == "untested", (row.status, row.detail)
    assert "wasn't served" in row.detail
    with pytest.raises(AssertionError):
        report.assert_ok()


PENDING: dict[str, list] = {}


def resuming_agent(question: str, session_id: str) -> str:
    """Answers after running the tool, and resumes that conversation (asking the model)
    only when the next question comes."""
    pending = PENDING.pop(session_id, None)
    if pending is not None:
        _MODEL.invoke(pending)  # the next turn's first model call
    messages: list = [HumanMessage(question)]
    reply = _MODEL.invoke(messages)
    messages.append(reply)
    if not reply.tool_calls:
        return str(reply.content) or "Sorry."
    for c in reply.tool_calls:
        out = _BY_NAME[c["name"]].invoke(c["args"])
        messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
    PENDING[session_id] = messages
    return "I looked that up; details follow."


def test_the_follow_up_turn_cant_serve_the_scenarios_empty_turn() -> None:
    PENDING.clear()
    report = sweep(resuming_agent, "Where is order 42?", include=["narration"])
    row = by_name(report.results)[NAME]
    assert row.status == "untested", (row.status, row.detail)


def placeholder_crash_agent(question: str) -> str:
    """Uses a field of the tool's result: the sweep's placeholder string has none."""
    messages: list = [HumanMessage(question)]
    for _ in range(6):
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content) or "Sorry."
        for c in reply.tool_calls:
            out = _BY_NAME[c["name"]].invoke(c["args"])
            messages.append(ToolMessage(out["status"], tool_call_id=c["id"]))  # type: ignore[index]
    return "Sorry."


def test_a_tool_whose_normal_call_hit_the_placeholder_isnt_used() -> None:
    report = sweep(
        placeholder_crash_agent, "Where is order 42?", include=["normal_call", "narration"]
    )
    rows = by_name(report.results)
    assert all(r.status == "untested" for r in report.results if r.kind == "normal_call"), (
        report.table()
    )
    assert rows[NAME].status == "untested", rows[NAME].detail
    assert not report.failures, report.table()
