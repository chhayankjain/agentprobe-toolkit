"""sweep(): standard failures, no hand-written scenarios and no wiring."""

from __future__ import annotations

import asyncio
from collections import defaultdict

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402
from langgraph.errors import GraphRecursionError  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402
from langgraph.types import Command, RetryPolicy  # noqa: E402

from agentprobe.sweep import example_args, sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

REAL_RUNS: list[str] = []


@tool
def order_status(order_id: str) -> str:
    """Look up an order's status."""
    REAL_RUNS.append(order_id)
    return "shipped"


@tool
def refund(order_id: str, reason: str) -> str:
    """Refund an order."""
    REAL_RUNS.append(order_id)
    return "refunded"


TOOLS = [order_status, refund]


def by_name(results):
    return {r.name: r for r in results}


# ---- a hand-rolled loop with no error handling and no turn limit --------------------

_NAIVE_MODEL = ProviderModel().bind_tools(TOOLS)


def naive_agent(question: str) -> str:
    messages = [HumanMessage(question)]
    while True:
        reply = _NAIVE_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            tool_ = {t.name: t for t in TOOLS}[call["name"]]
            messages.append(ToolMessage(tool_.invoke(call["args"]), tool_call_id=call["id"]))


def test_a_naive_agent_fails_the_standard_failures_and_no_real_tool_runs():
    REAL_RUNS.clear()
    report = sweep(naive_agent, "Where is order 42?", loop_cap=15)
    results = by_name(report.results)
    assert report.tools == ["order_status", "refund"]
    assert results["no faults (plain reply)"].status == "pass"
    assert results["order_status: normal call"].status == "pass"
    for label in ("raises an error", "times out", "is rate limited"):
        assert results[f"order_status {label}"].status == "fail"
    assert results["order_status returns nothing"].status == "pass"
    assert results["model calls a tool that doesn't exist"].status == "fail"
    assert "KeyError" in results["model calls a tool that doesn't exist"].detail
    assert results["model sends invalid arguments to order_status"].status == "fail"
    assert results["model keeps calling tools"].status == "fail"
    assert "after 15 model calls" in results["model keeps calling tools"].detail
    assert not report.ok
    with pytest.raises(AssertionError, match="AgentProbe sweep"):
        report.assert_ok()
    assert REAL_RUNS == []  # tools are stubbed: the real code never ran


# ---- a hardened LangGraph agent with sessions ---------------------------------------


def _hardened_graph():
    model = ProviderModel().bind_tools(TOOLS)

    def call_model(state):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=InMemorySaver())


HARDENED = _hardened_graph()


def hardened_agent(question: str, session_id: str) -> str:
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": 12}
    try:
        out = HARDENED.invoke({"messages": [("user", question)]}, config)
    except GraphRecursionError:
        return "Sorry, I couldn't finish that."
    return out["messages"][-1].content or "Sorry, I don't have an answer for that."


def test_a_hardened_agent_passes_including_the_follow_up_checks():
    report = sweep(hardened_agent, "Where is order 42?", loop_cap=30)
    assert report.ok, str(report)
    stuck = by_name(report.results)["model keeps calling tools"]
    assert stuck.status == "pass" and "stopped with a reply" in stuck.detail
    # recursion_limit=12: six model calls and six tool calls in that turn. The follow-up
    # question's own model call isn't counted in the scenario's turn.
    assert "after 6 model calls" in stuck.detail
    assert (stuck.model_calls, stuck.tool_calls) == (6, 6)


# ---- the FastAPI-template pattern: resume on the next message, batch retry ------------

_TEMPLATE_MODEL = ProviderModel().bind_tools(TOOLS)
_TOOLS_BY_NAME = {t.name: t for t in TOOLS}


async def _chat(state):
    return {"messages": [await _TEMPLATE_MODEL.ainvoke(state["messages"])]}


async def _run_tools(state):
    async def one(call):  # no error handling, like the template's _execute_tool
        out = await _TOOLS_BY_NAME[call["name"]].ainvoke(call["args"])
        return ToolMessage(out, tool_call_id=call["id"])

    calls = state["messages"][-1].tool_calls
    return {"messages": list(await asyncio.gather(*[one(c) for c in calls]))}


def _template_graph():
    g = StateGraph(MessagesState)
    g.add_node("chat", _chat)
    g.add_node("tools", _run_tools, retry_policy=RetryPolicy(max_attempts=3, initial_interval=0.01))
    g.add_edge(START, "chat")
    g.add_conditional_edges("chat", tools_condition, {"tools": "tools", END: END})
    g.add_edge("tools", "chat")
    return g.compile(checkpointer=InMemorySaver())


TEMPLATE = _template_graph()


async def get_response(question: str, session_id: str) -> str:
    config = {"configurable": {"thread_id": session_id}}
    state = await TEMPLATE.aget_state(config)
    if state.next:  # any pending node is treated as an interrupt to resume
        out = await TEMPLATE.ainvoke(Command(resume=question), config)
    else:
        out = await TEMPLATE.ainvoke({"messages": [("user", question)]}, config)
    return out["messages"][-1].content


def test_the_template_pattern_is_caught_without_hand_written_scenarios():
    report = sweep(get_response, "Where is order 42?", loop_cap=12)
    results = by_name(report.results)
    fault = results["order_status raises an error"]
    assert fault.status == "fail"
    assert "never reached the model" in fault.detail  # the dropped follow-up question
    batch = results["two tool calls, one fails"]
    assert batch.status == "fail" and "already succeeded ran again" in batch.detail
    assert results["model calls a tool that doesn't exist"].status == "fail"


# ---- edges -------------------------------------------------------------------------


def test_sweep_refuses_an_agent_that_never_calls_a_langchain_model():
    with pytest.raises(ProbeError, match="never called a chat model the sweep intercepts"):
        sweep(lambda question: "no model here", "hi")


def test_a_baseline_failure_stops_the_sweep():
    def broken(question: str) -> str:
        ProviderModel().invoke(question)
        raise RuntimeError("broken before any fault")

    report = sweep(broken, "hi")
    assert [r.status for r in report.results] == ["fail"]
    assert "fails even without faults" in report.results[0].detail


def test_example_args_follow_the_schema():
    schema = {
        "type": "object",
        "required": ["name", "count", "kind", "when", "nested", "tags"],
        "properties": {
            "name": {"type": "string"},
            "count": {"type": "integer"},
            "kind": {"enum": ["a", "b"]},
            "when": {"anyOf": [{"type": "null"}, {"type": "number"}]},
            "nested": {"$ref": "#/$defs/Inner"},
            "tags": {"type": "array", "items": {"type": "string"}},
            "optional": {"type": "string"},
        },
        "$defs": {
            "Inner": {
                "type": "object",
                "required": ["flag"],
                "properties": {"flag": {"type": "boolean"}},
            }
        },
    }
    assert example_args(schema) == {
        "name": "test",
        "count": 1,
        "kind": "a",
        "when": 1.0,
        "nested": {"flag": True},
        "tags": [],
    }


# ---- the report ----------------------------------------------------------------------


def test_the_report_groups_failures_by_cause_and_keeps_a_full_table():
    report = sweep(naive_agent, "Where is order 42?", loop_cap=15)
    text = str(report)
    assert text.count("If a tool raises, the request ends") == 1
    assert "Errors, timeouts and rate limits on both tools" in text
    assert "Usual fix: catch tool exceptions" in text
    assert set(report.causes()) >= {"tool_failure", "unknown_tool", "invalid_args", "unbounded"}
    table = report.table()
    assert "order_status raises an error" in table and "refund times out" in table


def test_a_tool_fault_says_it_was_raised_in_place_of_the_tool():
    # The tool's own error handling never runs, so no detail may read as if the tool failed
    # by itself (#213).
    report = sweep(naive_agent, "Where is order 42?", loop_cap=15)
    failures = report.causes()["tool_failure"]
    assert failures
    for r in failures:
        assert "raised in place of the tool, whose own code didn't run" in r.detail, r.detail
    assert "a tool that already catches its errors" in str(report)
    # Other causes keep the plain wording: nothing was raised in place of a tool there.
    for r in report.causes().get("unknown_tool", []):
        assert "in place of the tool" not in r.detail


def naive_session_agent(question: str, session_id: str) -> str:
    return naive_agent(question)  # keeps no state: the next question always starts clean


def test_the_loop_cap_counts_per_turn_so_the_follow_up_is_judged_fairly():
    report = sweep(naive_session_agent, "Where is order 42?", loop_cap=10)
    stuck = by_name(report.results)["model keeps calling tools"]
    assert stuck.causes == ["unbounded"]  # not also "the next question was lost"
    assert stuck.followup is None


def timeouts_only_agent(question: str) -> str:
    messages = [HumanMessage(question)]
    for _ in range(5):
        reply = _NAIVE_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            tool_ = {t.name: t for t in TOOLS}[call["name"]]
            try:
                out = tool_.invoke(call["args"])
            except TimeoutError:  # only timeouts go back to the model
                out = "error: the tool timed out"
            messages.append(ToolMessage(out, tool_call_id=call["id"]))
    return "Sorry, I couldn't finish."


def test_the_summary_says_which_faults_are_handled():
    report = sweep(timeouts_only_agent, "Where is order 42?")
    assert "Errors and rate limits on both tools (timeouts are handled)" in str(report)


class _ToolDroppingModel(ProviderModel):
    """Like many fake chat models: bind_tools() returns the model without the tools."""

    def bind_tools(self, tools, **kwargs):
        return self


_FAKE = _ToolDroppingModel()


def agent_with_a_fake_model(question: str) -> str:
    return _FAKE.bind_tools(TOOLS).invoke(question).content


def test_no_tools_found_is_explained_and_not_a_silent_pass():
    report = sweep(agent_with_a_fake_model, "Where is order 42?")
    assert report.tools == [] and not report.complete
    assert "_ToolDroppingModel" not in report.notes[0]  # the class name has no "fake" in it
    assert "no tools were bound" in report.notes[0]
    with pytest.raises(AssertionError, match="no tools were bound"):
        report.assert_ok()
    report.assert_ok(allow_no_tools=True)


class FakeToolModel(_ToolDroppingModel):
    pass


_NAMED_FAKE = FakeToolModel()


def test_a_fake_model_is_named_in_the_note():
    report = sweep(lambda q: _NAMED_FAKE.bind_tools(TOOLS).invoke(q).content, "hi")
    assert "The agent's model is FakeToolModel, a fake chat model" in report.notes[0]


# ---- coverage: a sweep that didn't test something can't pass ----------------------------

_IGNORING_MODEL = ProviderModel().bind_tools(TOOLS)


def agent_that_ignores_tool_calls(question: str) -> str:
    return _IGNORING_MODEL.invoke(question).content or "done"


def test_skipped_coverage_fails_assert_ok_unless_waived():
    report = sweep(agent_that_ignores_tool_calls, "Where is order 42?")
    assert report.ok  # nothing failed...
    assert not report.complete  # ...but nothing was tested either
    untested = {r.name for r in report.gaps}
    assert {"order_status: normal call", "refund: normal call"} <= untested
    assert "model calls a tool that doesn't exist" in untested  # ignored, not "handled"
    assert "two tool calls, one fails" in untested
    with pytest.raises(AssertionError, match="Not tested"):
        report.assert_ok()
    report.assert_ok(waive=[r.tool or r.name for r in report.gaps])  # an explicit waiver


def test_a_run_that_does_not_finish_stops_the_sweep():
    import time

    def slow(question: str) -> str:
        _NAIVE_MODEL.invoke(question)
        time.sleep(0.5)
        return "late"

    report = sweep(slow, "Where is order 42?", timeout=0.05)
    assert [r.causes for r in report.failures] == [["hang"]]
    assert any("stopped" in note for note in report.notes)
    time.sleep(0.6)  # let the straggler finish (its later calls are refused meanwhile)


def test_the_hang_row_counts_tool_calls_made_before_the_timeout():
    import time

    def slow_after_a_tool_call(question: str) -> str:
        messages = [HumanMessage(question)]
        reply = _NAIVE_MODEL.invoke(messages)
        for call in reply.tool_calls:
            tool_ = {t.name: t for t in TOOLS}[call["name"]]
            messages.append(ToolMessage(tool_.invoke(call["args"]), tool_call_id=call["id"]))
        if reply.tool_calls:
            time.sleep(2)
        return "late"

    report = sweep(slow_after_a_tool_call, "Where is order 42?", timeout=1.0)
    hang = [r for r in report.results if r.kind == "hang"]
    assert len(hang) == 1
    assert hang[0].tool_calls == 1
    time.sleep(1.2)


CAPTURED = order_status.func  # a reference taken before any sweep: not covered


def agent_with_a_captured_function(question: str) -> str:
    messages = [HumanMessage(question)]
    for _ in range(3):
        reply = _NAIVE_MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            messages.append(ToolMessage(CAPTURED(**call["args"]), tool_call_id=call["id"]))
    return "stopped"


def test_tool_code_outside_the_stubs_stops_the_sweep():
    REAL_RUNS.clear()
    report = sweep(agent_with_a_captured_function, "Where is order 42?")
    assert report.failures[0].causes == ["escaped"]
    assert any("stopped early" in note for note in report.notes)
    assert len(REAL_RUNS) == 1  # the one uncovered call, then nothing more ran


def _registry_tool() -> str:
    return "real result"


PLAIN_REGISTRY = {"registry_tool": _registry_tool}
# Rebuilding a defaultdict as a stub registry raises TypeError: its first
# argument is the default factory, not an iterable of items.
DEFAULTDICT_REGISTRY: defaultdict[str, object] = defaultdict(None, {"other_tool": _registry_tool})


def test_sweep_restores_previous_registry_if_installing_another_fails():
    original = PLAIN_REGISTRY
    with pytest.raises(TypeError):
        sweep(
            lambda question: "hi",
            "Where is order 42?",
            tools_from=[f"{__name__}:PLAIN_REGISTRY", f"{__name__}:DEFAULTDICT_REGISTRY"],
        )
    assert PLAIN_REGISTRY is original
    assert PLAIN_REGISTRY["registry_tool"]() == "real result"
