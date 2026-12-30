"""sweep(slow_tool=...): a tool that takes a while must still have its result used.

Opt-in, because it takes real time. The tool takes the given seconds, then returns its
usual result; the scenario records how long it actually took, and checks the result
reached the model and the user got a reply. A timer that gives up on the tool, such as a
streaming keepalive built on asyncio.wait_for (it cancels the read it waits on), drops it.
Delays here are fractions of a second: the delay is what the app's timer is measured
against, so CI doesn't need a real 30 s one.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import re

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import STUB_RESULT, sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep_streaming import StreamingProviderModel  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning"
)

QUESTION = "Where is order 42?"
SLOW = 1.0  # seconds the tool takes
# The streaming route's quiet interval while a tool runs: shorter than the tool. The
# routes only wait with it while a tool is running, so a slow model call on a busy CI
# runner can't trip it before the tool starts.
KEEPALIVE = 0.4


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return "shipped"


@tool
async def track(order_id: str) -> str:
    """Track an order's parcel."""
    return "in transit"


def _graph(tools):
    model = StreamingProviderModel().bind_tools(tools)

    def call_model(state):
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(tools, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


SYNC_GRAPH = _graph([lookup])
ASYNC_GRAPH = _graph([track])


def _sse_route(graph, *, fixed: bool):
    """A streaming route that sends a keepalive while the agent is quiet. The buggy one
    waits with asyncio.wait_for, which cancels the pending read when the keepalive fires;
    the fixed one keeps that read pending and waits on it with asyncio.wait. Both only
    send keepalives while a tool runs."""

    async def route(question: str) -> str:
        events = graph.astream_events({"messages": [HumanMessage(question)]}, version="v2")
        stream = events.__aiter__()
        text, pending, in_tool = "", None, False
        while True:
            quiet = KEEPALIVE if in_tool else None
            if fixed:
                pending = pending or asyncio.ensure_future(stream.__anext__())
                done, _ = await asyncio.wait({pending}, timeout=quiet)
                if not done:
                    continue  # ": keepalive"
                read, pending = pending, None
                try:
                    event = read.result()
                except StopAsyncIteration:
                    break
            else:
                try:
                    event = await asyncio.wait_for(stream.__anext__(), timeout=quiet)
                except StopAsyncIteration:
                    break
                except TimeoutError:
                    continue  # ": keepalive"
            if event["event"] in ("on_tool_start", "on_tool_end"):
                in_tool = event["event"] == "on_tool_start"
            if event["event"] == "on_chat_model_stream":
                chunk = event["data"]["chunk"]
                if isinstance(chunk, AIMessageChunk) and isinstance(chunk.content, str):
                    text += chunk.content
        return text

    return route


_MODEL = ProviderModel().bind_tools([lookup])


def _invoke_agent(run_tool=lambda call: lookup.invoke(call)):
    """A plain request/response loop; *run_tool* runs one tool call and returns its
    ToolMessage, or a string to answer the user with instead."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(6):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                out = run_tool({**call, "type": "tool_call"})
                if isinstance(out, str):
                    return out
                messages.append(out)
        return "Stopped."

    return agent


def _with_deadline(on_timeout):
    """Runs the tool with a deadline shorter than the slow tool; *on_timeout* decides."""
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)

    def run_tool(call):
        future = pool.submit(lookup.invoke, call)
        try:
            return future.result(timeout=KEEPALIVE)
        except concurrent.futures.TimeoutError:
            return on_timeout()

    return _invoke_agent(run_tool)


def _slow(report):
    (result,) = [r for r in report.results if r.kind == "tool_slow"]
    return result


def _measured(detail: str) -> float:
    return float(re.search(r"after ([0-9.]+) s", detail).group(1))


def test_a_request_response_agent_waits_for_a_slow_tool():
    report = sweep(_invoke_agent(), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    slow = _slow(report)
    assert slow.status == "pass", slow
    assert slow.name == f"lookup takes {SLOW:g} s to return"
    assert "and its result reached the model" in slow.detail
    assert _measured(slow.detail) >= SLOW  # the delay really happened
    report.assert_ok()


@pytest.mark.parametrize("graph", [SYNC_GRAPH, ASYNC_GRAPH], ids=["sync-tool", "async-tool"])
def test_a_keepalive_that_cancels_the_pending_read_drops_the_slow_result(graph):
    report = sweep(_sse_route(graph, fixed=False), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    slow = _slow(report)
    assert slow.status == "fail" and slow.causes == ["slow_dropped"], slow
    assert "never reached the model, and the user got no reply" in slow.detail
    with pytest.raises(AssertionError, match="A slow tool's result never reaches the model"):
        report.assert_ok()


def test_an_async_tool_cancelled_by_the_keepalive_says_when():
    slow = _slow(
        sweep(_sse_route(ASYNC_GRAPH, fixed=False), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    )
    # The evidence points at the timer: the tool was stopped at the keepalive interval.
    stopped = re.search(
        rf"the app stopped the tool after ([\d.]+) s of its {SLOW:g} s \(CancelledError\)",
        slow.detail,
    )
    assert stopped, slow.detail
    assert KEEPALIVE - 0.05 <= float(stopped.group(1)) < SLOW


@pytest.mark.parametrize("graph", [SYNC_GRAPH, ASYNC_GRAPH], ids=["sync-tool", "async-tool"])
def test_a_keepalive_that_keeps_the_read_pending_passes(graph):
    report = sweep(_sse_route(graph, fixed=True), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    slow = _slow(report)
    assert slow.status == "pass", slow
    assert _measured(slow.detail) >= SLOW
    assert slow.answer  # the model's reply streamed through after the slow tool
    report.assert_ok()


def test_a_deadline_that_ends_quietly_drops_the_result():
    report = sweep(_with_deadline(lambda: ""), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    slow = _slow(report)
    assert slow.status == "fail" and slow.causes == ["slow_dropped"], slow


def test_a_deadline_with_a_message_is_a_warning_to_check():
    report = sweep(
        _with_deadline(lambda: "Order lookup is taking too long, try again."),
        QUESTION,
        include=["tool_slow"],
        slow_tool=SLOW,
    )
    slow = _slow(report)
    assert slow.status == "warn", slow
    assert "the app replied without it" in slow.detail
    assert "Slow tool result not used (1)" in str(report)
    report.assert_ok()  # a warning: the app chose a deadline and told the user


def test_a_deadline_that_raises_ends_the_request():
    def raise_timeout():
        raise TimeoutError("lookup took too long")

    report = sweep(_with_deadline(raise_timeout), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    slow = _slow(report)
    assert slow.status == "fail" and slow.causes == ["slow_crash"], slow
    assert "TimeoutError: lookup took too long" in slow.detail


def test_a_result_sent_under_the_wrong_id_is_not_delivered():
    def wrong_id(call):
        return ToolMessage(lookup.invoke(call["args"]), tool_call_id="call_other")

    slow = _slow(sweep(_invoke_agent(wrong_id), QUESTION, include=["tool_slow"], slow_tool=SLOW))
    assert slow.status == "fail" and "never reached the model" in slow.detail, slow
    assert slow.causes == ["unpaired_tool_call"]


def _full(**kwargs):
    return sweep(_sse_route(SYNC_GRAPH, fixed=True), QUESTION, **kwargs)


def test_it_only_runs_when_asked_for():
    report = _full()
    assert not [r for r in report.results if r.kind == "tool_slow"]
    assert "slow" not in str(report).lower()


def test_a_full_sweep_with_slow_tool_runs_it_once():
    report = _full(slow_tool=SLOW)
    assert _slow(report).status == "pass"
    assert "slow tool waited for" in str(report)


def test_a_mapping_picks_the_tool():
    report = sweep(_invoke_agent(), QUESTION, include=["tool_slow"], slow_tool={"lookup": SLOW})
    assert _slow(report).tool == "lookup"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"include": ["tool_slow"]}, "needs a delay: pass slow_tool="),
        ({"include": ["normal_call"], "slow_tool": 1}, 'leaves out "tool_slow"'),
        ({"slow_tool": 0}, "must be a positive number of seconds"),
        ({"slow_tool": True}, "takes seconds as a number"),
        ({"slow_tool": "35"}, "takes seconds as a number"),
        ({"slow_tool": 5, "timeout": 5}, "must be below the sweep's timeout"),
        ({"slow_tool": {}}, "names no tool"),
    ],
)
def test_bad_settings_are_rejected_before_anything_runs(kwargs, match):
    calls = []

    def agent(question: str) -> str:
        calls.append(question)
        return "hi"

    with pytest.raises(ProbeError, match=re.escape(match)):
        sweep(agent, QUESTION, **kwargs)
    assert calls == []


def test_an_unknown_tool_name_is_rejected():
    with pytest.raises(ProbeError, match="slow_tool names search, which the sweep doesn't test"):
        sweep(_invoke_agent(), QUESTION, slow_tool={"search": SLOW})


def test_the_stub_result_is_what_must_arrive():
    # The scenario's tool returns the sweep's usual stub result after the delay.
    report = sweep(_invoke_agent(), QUESTION, include=["tool_slow"], slow_tool=SLOW)
    assert STUB_RESULT not in _slow(report).detail  # details describe, never echo results


def test_conflicting_results_under_the_slow_calls_id_are_not_delivered():
    """The expected result and a stale one under the same tool-call ID: the model can't
    tell which is the call's, so the result doesn't count as delivered."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(6):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                real = lookup.invoke({**call, "type": "tool_call"})
                messages.append(real)
                messages.append(ToolMessage("stale cached result", tool_call_id=call["id"]))
        return "Stopped."

    report = sweep(agent, QUESTION, include=["tool_slow"], slow_tool=SLOW)
    slow = _slow(report)
    assert slow.status == "fail" and slow.causes == ["not_delivered"], slow
    assert "more than one result under the slow call's tool-call ID" in slow.detail
    assert _measured(slow.detail) >= SLOW  # the delay still happened, and is reported


def test_a_result_that_reaches_the_model_only_on_the_next_question_is_not_delivered():
    """The agent answers before using the slow result, then sends it to the model with the
    user's next question. That's too late for the turn that asked: with the follow-up
    question enabled, the scenario must not pass."""
    pending: dict[str, list] = {}

    def agent(question: str, session_id: str) -> str:
        messages = [*pending.pop(session_id, []), HumanMessage(question)]
        reply = _MODEL.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:  # run the tool, but answer before using its result
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        pending[session_id] = messages
        return "Looking that up, I'll get back to you."

    for followup in (True, False):
        slow = _slow(
            sweep(agent, QUESTION, include=["tool_slow"], slow_tool=SLOW, followup=followup)
        )
        assert slow.status == "warn", (followup, slow)
        assert "its result never reached the model" in slow.detail
