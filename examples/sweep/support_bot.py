"""A small LangGraph support bot, built the usual way: a real provider model and real
tools, created at import time. Nothing in it knows about AgentProbe."""

from __future__ import annotations

from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from openai import RateLimitError

ORDERS = {"42": "shipped", "7": "processing"}


@tool
def lookup_order(order_id: str) -> str:
    """Look up an order's status."""
    return ORDERS.get(order_id, "unknown order")


@tool
def refund_order(order_id: str, reason: str) -> str:
    """Refund an order."""
    return f"refund for order {order_id} started"


TOOLS = [lookup_order, refund_order]


def build_chat(*, hardened: bool):
    """The bot's entry point: ``chat(question, session_id) -> reply``.

    ``hardened=False`` is LangGraph's default setup; ``hardened=True`` sends tool
    errors back to the model, stops a looping model with a clear reply, never returns
    an empty reply, drops a tool call that was cut off, and says so when the model is
    rate limited."""
    model = ChatOpenAI(model="gpt-4o-mini").bind_tools(TOOLS)

    def call_model(state: MessagesState):
        reply = model.invoke(state["messages"])
        if hardened and reply.invalid_tool_calls:
            # A tool call cut off at the token limit never runs, so it never gets a result,
            # and OpenAI refuses a conversation with such a call. Keep only the text.
            reply = AIMessage(reply.content, id=reply.id)
        return {"messages": [reply]}

    graph = StateGraph(MessagesState)
    graph.add_node("agent", call_model)
    # LangGraph's default ToolNode sends only argument-validation errors back to the
    # model and re-raises everything else; handle_tool_errors=True sends all of them.
    graph.add_node(
        "tools", ToolNode(TOOLS, handle_tool_errors=True) if hardened else ToolNode(TOOLS)
    )
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", tools_condition)
    graph.add_edge("tools", "agent")
    app = graph.compile(checkpointer=InMemorySaver())

    def chat(question: str, session_id: str) -> str:
        config = {"configurable": {"thread_id": session_id}}
        if hardened:
            config["recursion_limit"] = 12
        try:
            out = app.invoke({"messages": [("user", question)]}, config)
        except GraphRecursionError:
            if not hardened:
                raise
            return "Sorry, I couldn't finish that. Please try again."
        except RateLimitError:
            if not hardened:
                raise
            return "Sorry, I can't answer right now. Please try again in a minute."
        reply = out["messages"][-1].content
        if hardened and not reply:  # the model answered with nothing: say so
            return "Sorry, I don't have an answer for that. Please try again."
        return reply

    return chat


chat = build_chat(hardened=True)
