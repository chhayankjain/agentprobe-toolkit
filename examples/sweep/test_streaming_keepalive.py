"""Reproduce a cancelled stream and verify the fix with a short, offline sweep."""

import asyncio

import pytest

pytest.importorskip("langchain_openai")

from langchain_core.messages import HumanMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402

KEEPALIVE = 0.2
DELAY = 0.6


@tool
async def lookup(order_id: str) -> str:
    """Find the status of an order."""
    return "shipped"


def build_graph():
    model = ChatOpenAI(
        model="gpt-4o-mini", api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0
    ).bind_tools([lookup])

    async def answer(state: MessagesState):
        return {"messages": [await model.ainvoke(state["messages"])]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", answer)
    graph.add_node("tools", ToolNode([lookup], handle_tool_errors=True))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    return graph.compile()


async def read_event(stream, timeout, *, fixed):
    if not fixed:
        # A keepalive timeout cancels the stream's pending read.
        return await asyncio.wait_for(anext(stream), timeout)

    # Keep the same read alive across keepalives. A real route would send
    # a heartbeat each time the wait returns without a completed task.
    pending = asyncio.create_task(anext(stream))
    try:
        while not pending.done():
            await asyncio.wait({pending}, timeout=timeout)
        return pending.result()
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)


def streaming_chat(*, fixed):
    graph = build_graph()

    async def chat(question):
        stream = graph.astream_events({"messages": [HumanMessage(question)]}, version="v2")
        in_tool = False
        text = ""
        while True:
            try:
                event = await read_event(stream, KEEPALIVE if in_tool else None, fixed=fixed)
            except TimeoutError:
                continue
            except StopAsyncIteration:
                return text
            if event["event"] == "on_tool_start":
                in_tool = True
            elif event["event"] == "on_tool_end":
                in_tool = False
            elif event["event"] == "on_chat_model_stream":
                content = event["data"]["chunk"].content
                if isinstance(content, str):
                    text += content

    return chat


@pytest.mark.parametrize("fixed", [False, True], ids=["cancelled-read", "pending-read"])
def test_keepalive(fixed):
    report = sweep(
        streaming_chat(fixed=fixed), "Where is order 42?", include=["tool_slow"], slow_tool=DELAY
    )
    row = next(r for r in report.results if r.kind == "tool_slow")
    print(row.detail)
    if fixed:
        assert row.status == "pass" and row.answer, report
        report.assert_ok()
    else:
        assert row.status == "fail" and "slow_dropped" in row.causes, report
        assert "CancelledError" in row.detail and "user got no reply" in row.detail
