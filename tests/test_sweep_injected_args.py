"""A tool that also gets LangGraph's injected state and tool-call ID, and fills in
defaults, is still matched to the call the model asked for, and a repeat is still found
when the app runs it again with a new tool-call ID (found on an open-source app after
1.9.0)."""

from __future__ import annotations

from typing import Annotated

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import InjectedToolCallId, tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402


@tool
def geocode(
    query: str,
    state: Annotated[dict, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
    max_rows: int = 3,
) -> str:
    """Find a place."""
    return f"found {query}"


_MODEL = ProviderModel().bind_tools([geocode])


def _graph():
    def call_model(state):
        return {"messages": [_MODEL.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode([geocode], handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


GRAPH = _graph()


def graph_agent(question: str) -> str:
    out = GRAPH.invoke({"messages": [("user", question)]}, {"recursion_limit": 12})
    return out["messages"][-1].content


def test_a_batch_on_a_tool_with_injected_arguments_passes():
    report = sweep(graph_agent, "Where is Berlin?", include=["batch"])
    result = report.result("batch")
    assert result.status == "pass", result
    report.assert_ok()


def test_a_repeat_is_found_despite_a_new_tool_call_id():
    """The repeated call gets a fresh injected tool_call_id; it's still the same call."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(5):
            reply = _MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                tc = {**call, "args": {**call["args"], "state": {}}, "type": "tool_call"}
                try:
                    result = geocode.invoke(tc)
                except Exception:  # noqa: BLE001 - retry once
                    result = geocode.invoke(tc)
                messages.append(ToolMessage(result.content, tool_call_id=call["id"]))
            last = reply.tool_calls[-1]
            again = {**last, "args": {**last["args"], "state": {}}, "id": "again"}
            geocode.invoke({**again, "type": "tool_call"})  # ran again, with a new ID
        return "Stopped."

    report = sweep(agent, "Where is Berlin?", include=["batch"])
    result = report.result("batch")
    assert result.status == "fail" and "ran again" in result.detail, result
    assert "tool_call_id" not in result.detail and "state" not in result.detail


@tool
def server_time(tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
    """Return the server time."""
    return "12:00"


@tool
def server_date(tool_call_id: Annotated[str, InjectedToolCallId]) -> str:
    """Return the server date."""
    return "2026-12-17"


_NO_ARG_MODEL = ProviderModel().bind_tools([server_time, server_date])
_NO_ARG_TOOLS = {"server_time": server_time, "server_date": server_date}


def test_a_repeat_of_a_tool_with_only_injected_arguments_is_found():
    """No argument the model can see: every run of the tool is the same call, whatever
    tool_call_id it was given."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(5):
            reply = _NO_ARG_MODEL.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                tool_ = _NO_ARG_TOOLS[call["name"]]
                try:
                    result = tool_.invoke({**call, "type": "tool_call"})
                except Exception:  # noqa: BLE001 - errors go back to the model
                    result = ToolMessage("error", tool_call_id=call["id"])
                messages.append(ToolMessage(result.content, tool_call_id=call["id"]))
            last = reply.tool_calls[-1]
            _NO_ARG_TOOLS[last["name"]].invoke({**last, "id": "again", "type": "tool_call"})
        return "Stopped."

    report = sweep(agent, "What's the date and time?", include=["batch"])
    result = report.result("batch")
    assert result.status == "fail" and "ran again" in result.detail, result
