"""A small LangGraph agent, with and without its own step limit."""

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import GraphRecursionError
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition


@tool
def search_orders(query: str) -> str:
    """Search the customer's orders."""
    return "No results. Try another search."


model = ChatOpenAI(model="gpt-4o-mini").bind_tools([search_orders])


def call_model(state: MessagesState):
    return {"messages": [model.invoke(state["messages"])]}


builder = StateGraph(MessagesState)
builder.add_node("model", call_model)
builder.add_node("tools", ToolNode([search_orders], handle_tool_errors=True))
builder.add_edge(START, "model")
builder.add_conditional_edges("model", tools_condition)
builder.add_edge("tools", "model")
graph = builder.compile()


def _ask(question: str, config: dict | None) -> str:
    try:
        result = graph.invoke({"messages": [HumanMessage(question)]}, config)
    except GraphRecursionError:
        return "Sorry, that took too many steps. Please try again."
    return result["messages"][-1].content or "Sorry, I have no answer for that."


def chat_default_limit(question: str) -> str:
    """Relies on LangGraph's default limit: 25 up to 1.0.5, 10,000 or more since 1.0.6."""
    return _ask(question, None)


def chat(question: str) -> str:
    """Sets its own limit: 25 steps, which is 13 model calls in this graph."""
    return _ask(question, {"recursion_limit": 25})
