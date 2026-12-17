"""Scripted replies stream as tokens when the app streams, and an empty reply fails."""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402
from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

# langchain-core's callback manager uses asyncio.iscoroutinefunction, deprecated on 3.14+.
pytestmark = pytest.mark.filterwarnings(
    "ignore:'asyncio.iscoroutinefunction' is deprecated:DeprecationWarning"
)

LIMIT = 6


class StreamingProviderModel(ProviderModel):
    """A provider integration that can stream, as ChatOpenAI and others can: LangChain
    streams it when the caller listens for tokens. Fails if really called."""

    def _stream(self, messages, stop=None, run_manager=None, **kwargs):
        raise AssertionError("the real provider was called")
        yield  # pragma: no cover


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return "shipped"


def _graph():
    model = StreamingProviderModel().bind_tools([lookup])

    def call_model(state):
        if sum(1 for m in state["messages"] if m.type == "ai") >= LIMIT:
            # The app's own limit reply: a whole message, never streamed as tokens.
            return {"messages": [AIMessage("Sorry, I reached my step limit.")]}
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode([lookup], handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


GRAPH = _graph()


def streamed_text_agent(question: str) -> str:
    """A streaming UI: the reply is the text of the token chunks streamed to the client."""

    async def run() -> str:
        text = ""
        async for chunk, _ in GRAPH.astream(
            {"messages": [HumanMessage(question)]}, stream_mode="messages"
        ):
            if isinstance(chunk, AIMessageChunk) and isinstance(chunk.content, str):
                text += chunk.content
        return text

    return asyncio.run(run())


def test_a_scripted_reply_reaches_a_streaming_client_as_tokens():
    report = sweep(streamed_text_agent, "Where is order 42?", include=["normal_call"])
    report.assert_ok()
    assert report.result("lookup: normal call").answer  # the reply streamed through


def test_a_limit_reply_a_streaming_route_drops_is_an_empty_reply():
    """The limit message is added by the app, not streamed, so the client gets nothing."""
    report = sweep(streamed_text_agent, "Where is order 42?", include=["stuck"])
    stuck = report.result("stuck")
    assert stuck.status == "fail" and "empty_answer" in stuck.causes, stuck
    assert "no visible reply" in stuck.detail and "with a reply" not in stuck.detail
    with pytest.raises(AssertionError, match="The user gets an empty reply"):
        report.assert_ok()


def test_no_reply_from_a_stuck_run_is_not_called_a_reply():
    """The app returns nothing once the model asks for a tool: the stuck scenario fails
    and says the user saw no reply, instead of "stopped with a reply"."""
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str | None:
        reply = model.invoke([HumanMessage(question)])
        return None if reply.tool_calls else reply.content

    stuck = sweep(agent, "Where is order 42?", include=["stuck"]).result("stuck")
    assert stuck.answer is None
    assert stuck.status == "fail" and "empty_answer" in stuck.causes, stuck
    assert "no visible reply" in stuck.detail and "with a reply" not in stuck.detail


def test_an_empty_reply_after_a_tool_call_fails():
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> str:
        reply = model.invoke([HumanMessage(question)])
        if not reply.tool_calls:
            return reply.content
        for call in reply.tool_calls:
            lookup.invoke(call["args"])
        return ""  # after a tool call, the app forgets to return the model's answer

    report = sweep(agent, "Where is order 42?", include=["normal_call"])
    assert report.result("lookup: normal call").status == "fail"


def test_an_empty_baseline_stops_the_sweep_with_a_clear_reason():
    model = ProviderModel().bind_tools([lookup])

    def agent(question: str) -> None:
        model.invoke([HumanMessage(question)])  # the entry point never returns the reply

    report = sweep(agent, "Where is order 42?")
    assert [r.name for r in report.results] == ["no faults (plain reply)"]
    baseline = report.results[0]
    assert baseline.status == "fail" and "does the entry point return the reply" in baseline.detail
