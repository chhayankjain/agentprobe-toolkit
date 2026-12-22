"""Sweep results stay true on agents that handle things correctly (1.10 review).

- A crash on the sweep's placeholder result (a tool that returns a dict) is a waivable gap,
  not an unwaivable crash "where nothing was made to fail".
- A result that reaches the model through a summarizer or a structured-output request is
  delivered, for the error-message scenarios and the slow-tool scenario alike.
- A slow call without a tool-call ID that the app dropped and re-asked for isn't a pass.
- A bounded agent that stops after the last error message, with a reply, isn't "not
  delivered".
- A declared tool whose normal call ends the turn stays visible in a targeted sweep.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import importlib

import pytest

pytest.importorskip("langgraph")

from langchain_core.language_models import BaseChatModel  # noqa: E402
from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_core.utils.function_calling import convert_to_openai_tool  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402

pytestmark = pytest.mark.filterwarnings(
    "ignore:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning"
)


class ProviderModel(BaseChatModel):
    """A provider integration the sweep intercepts; fails if really called."""

    @property
    def _llm_type(self) -> str:
        return "provider-stand-in"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the real provider was called")

    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)


def _schema(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": "x",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
    }


# Plain-function registries for tools_from, read through the module the sweep resolves
# (pytest may import this file under another name).
def order_status(order_id: str) -> dict:
    return {"status": "shipped"}


def lookup_plain(order_id: str) -> str:
    return "real"


DICT_TOOLS = {"order_status": order_status}
PLAIN_TOOLS = {"lookup": lookup_plain}
MOD = importlib.import_module("tests.test_sweep_review_fixes")


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return "x"


class Answer(BaseModel):
    text: str


def _results(report, kind):
    return [r for r in report.results if r.kind == kind]


# ---- the placeholder result -----------------------------------------------------------


def _dict_reading_agent(question: str) -> str:
    """Reads a field of the dict its tool returns, as SDK apps do."""
    model = ProviderModel().bind(tools=[_schema("order_status")])
    messages = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        for call in reply.tool_calls:
            out = MOD.DICT_TOOLS[call["name"]](**call["args"])
            messages.append(ToolMessage(f"status={out['status']}", tool_call_id=call["id"]))
    return "stopped"


@pytest.mark.parametrize("include", [["tool_fault"], ["normal_call"], ["tool_empty"]])
def test_a_crash_on_the_placeholder_result_is_a_waivable_gap(include):
    spec = "tests.test_sweep_review_fixes:DICT_TOOLS"
    report = sweep(_dict_reading_agent, "q", tools_from=[spec], include=include)
    assert not any("crash" in r.causes for r in report.results), report.table()
    gaps = [r for r in report.results if r.tool == "order_status" and r.status == "untested"]
    assert gaps and all("placeholder" in r.detail for r in gaps), report.table()
    report.assert_ok(waive=["order_status"])  # the sweep made the tool's result a string


def test_a_crash_before_the_tool_is_called_is_still_a_crash():
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        reply = model.invoke([HumanMessage(question)])
        if reply.tool_calls:
            raise RuntimeError("the app broke before running the tool")
        return reply.content

    report = sweep(agent, "q", include=["normal_call"])
    (normal,) = _results(report, "normal_call")
    assert normal.status == "fail" and normal.causes == ["crash"], normal
    assert "before the tool was called" in normal.detail
    with pytest.raises(AssertionError):
        report.assert_ok(waive=["lookup"])


# ---- deliveries through a summarizer or a structured-output request -------------------


def _agent_with_final(final: str):
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            messages.append(lookup.invoke({**call, "type": "tool_call"}))
        if final == "structured":
            return ProviderModel().with_structured_output(Answer).invoke(messages).text or "ok"
        return ProviderModel().invoke(messages).content or "ok"  # a summarizer, no tools

    return agent


@pytest.mark.parametrize("final", ["structured", "summarizer"])
def test_an_error_message_read_by_a_final_request_is_delivered(final):
    report = sweep(
        _agent_with_final(final),
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "(lookup failed)"},
    )
    retry, persist = _results(report, "tool_error_reply")
    assert "not_delivered" not in retry.causes + persist.causes, report.table()
    assert retry.status == "untested", retry  # the agent never retried: not exercised
    assert persist.status == "pass", persist


@pytest.mark.parametrize("final", ["structured", "summarizer"])
def test_a_slow_result_read_by_a_final_request_is_delivered(final):
    report = sweep(_agent_with_final(final), "q", include=["tool_slow"], slow_tool=0.2)
    (slow,) = _results(report, "tool_slow")
    assert slow.status == "pass", slow


# ---- slow calls without a tool-call ID ------------------------------------------------


def test_a_dropped_slow_call_without_an_id_is_not_a_pass():
    """The app gives up on the slow tool and asks the model again; the re-issued call is
    fast. Without a tool-call ID, its result can't stand in for the slow call's."""
    model = ProviderModel().bind(tools=[_schema("lookup")])

    def agent(question: str) -> str:
        with concurrent.futures.ThreadPoolExecutor() as pool:
            messages = [HumanMessage(question)]
            for _ in range(6):
                reply = model.invoke(messages)
                if not reply.tool_calls:
                    return reply.content
                outs, gave_up = [], False
                for call in reply.tool_calls:
                    future = pool.submit(MOD.PLAIN_TOOLS[call["name"]], **call["args"])
                    try:
                        text = str(future.result(timeout=0.1))
                        outs.append(ToolMessage(text, tool_call_id=call["id"]))
                    except concurrent.futures.TimeoutError:
                        gave_up = True
                if gave_up:
                    continue  # drop this step, ask the model again
                messages += [reply, *outs]
            return "stopped"

    spec = "tests.test_sweep_review_fixes:PLAIN_TOOLS"
    report = sweep(agent, "q", tools_from=[spec], include=["tool_slow"], slow_tool=0.4)
    (slow,) = _results(report, "tool_slow")
    assert slow.status == "untested", slow
    assert "has no tool-call ID" in slow.detail


def test_a_retried_slow_call_says_the_rerun_was_used():
    async_model = ProviderModel().bind_tools([lookup])

    async def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(6):
            reply = await async_model.ainvoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                tool_call = {**call, "type": "tool_call"}
                try:
                    out = await asyncio.wait_for(lookup.ainvoke(tool_call), timeout=0.1)
                except TimeoutError:
                    out = await lookup.ainvoke(tool_call)  # retry once, no deadline
                messages.append(out)
        return "stopped"

    report = sweep(agent, "q", include=["tool_slow"], slow_tool=0.4)
    (slow,) = _results(report, "tool_slow")
    assert slow.status == "warn", slow
    assert "the re-run's result reached the model" in slow.detail
    assert "never reached the model" not in slow.detail


# ---- a bounded agent ------------------------------------------------------------------


def test_a_bounded_agent_that_stops_after_the_last_message_passes():
    from langgraph.errors import GraphRecursionError
    from langgraph.graph import START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode, tools_condition

    @tool
    def search(query: str) -> str:
        """Search."""
        return "x"

    model = ProviderModel().bind_tools([search])
    g = StateGraph(MessagesState)
    g.add_node("agent", lambda s: {"messages": [model.invoke(s["messages"])]})
    g.add_node("tools", ToolNode([search], handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    graph = g.compile()

    def agent(question: str) -> str:
        try:
            out = graph.invoke({"messages": [("user", question)]}, {"recursion_limit": 6})
        except GraphRecursionError:
            return "Sorry, I couldn't finish that."
        return out["messages"][-1].content or "Sorry."

    report = sweep(
        agent,
        "q",
        tools_catch_errors={"search": "(search failed: 503)"},
        include=["tool_error_reply", "stuck"],
        loop_cap=30,
    )
    persist = next(r for r in _results(report, "tool_error_reply") if "keeps" in r.name)
    assert persist.status == "pass" and not persist.causes, persist
    assert "its own limit" in persist.detail
    assert report.result("stuck").status == "pass"


# ---- targeted sweeps ------------------------------------------------------------------


def test_a_declared_tool_that_ends_the_turn_stays_in_a_targeted_sweep():
    @tool
    def done(order_id: str) -> str:
        """Finish."""
        return "x"

    tools = {"done": done, "lookup": lookup}
    model = ProviderModel().bind_tools(list(tools.values()))

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(6):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                if call["name"] == "done":
                    return "finished"  # a finishing tool ends the turn
                messages.append(tools[call["name"]].invoke({**call, "type": "tool_call"}))
        return "stopped"

    report = sweep(agent, "q", include=["tool_fault"], tools_catch_errors={"done": "(failed)"})
    done_faults = [r for r in report.results if r.tool == "done" and r.kind == "tool_fault"]
    assert len(done_faults) == 3 and all(r.status == "untested" for r in done_faults), (
        report.table()
    )
    assert all('add "tool_error_reply" to include' in r.detail for r in done_faults)
    with pytest.raises(AssertionError):
        report.assert_ok()


def test_tool_error_reply_with_nothing_declared_says_so():
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        return model.invoke([HumanMessage(question)]).content or "ok"

    report = sweep(agent, "q", include=["tool_error_reply"])
    (gap,) = _results(report, "tool_error_reply")
    assert gap.status == "untested" and "no tool is declared" in gap.detail


@pytest.mark.parametrize(
    "kwargs", [{"tools_catch_errors": {"t5": "(fail)"}}, {"slow_tool": {"t5": 0.1}}]
)
def test_a_tool_beyond_max_tools_says_how_to_include_it(kwargs):
    def make(i):
        def f(x: str) -> str:
            return "x"

        f.__name__ = f"t{i}"
        f.__doc__ = "d"
        return tool(f)

    model = ProviderModel().bind_tools([make(i) for i in range(6)])

    def agent(question: str) -> str:
        return model.invoke([HumanMessage(question)]).content or "ok"

    with pytest.raises(ProbeError, match=r"max_tools=5: raise max_tools= or name it in tools="):
        sweep(agent, "q", **kwargs)


# ---- the error message must be in the request right after the call -------------------


def _one_request_late_agent(question: str, *, planner_tools: bool = False) -> str:
    """After each tool call, first asks the model without the result (a planning
    request built from the question alone, no tools bound), then again with it."""
    model = ProviderModel().bind_tools([lookup])
    planner = ProviderModel().bind_tools([lookup]) if planner_tools else ProviderModel()
    messages = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "ok"
        results = [lookup.invoke({**call, "type": "tool_call"}) for call in reply.tool_calls]
        planner.invoke([HumanMessage(question)])  # the result isn't in this request
        messages.extend(results)  # it only arrives one request later
    return "stopped"


@pytest.mark.parametrize("bound", [False, True], ids=["planner-without-tools", "with-tools"])
def test_an_error_message_that_arrives_one_request_late_is_not_delivered(bound):
    report = sweep(
        lambda q: _one_request_late_agent(q, planner_tools=bound),
        "q",
        include=["tool_error_reply"],
        tools_catch_errors={"lookup": "(lookup failed)"},
    )
    results = _results(report, "tool_error_reply")
    assert len(results) == 2, report.table()
    for r in results:
        assert r.status == "fail" and "not_delivered" in r.causes, (r, report.table())
