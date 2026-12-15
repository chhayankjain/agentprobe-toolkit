"""The agent: a tool loop built once and cached."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache

from langchain_core.messages import HumanMessage, ToolMessage

# Imported by name: tests must replace these names here, in this module.
from .llm import get_model
from .tools import TOOLS

MAX_TURNS = 5


@lru_cache(maxsize=1)
def build_agent() -> Callable[[str], str]:
    """Bind the tools to the model once; later calls reuse this agent."""
    tools_by_name = {tool.__name__: tool for tool in TOOLS}
    model = get_model().bind_tools(TOOLS)

    def run(question: str) -> str:
        messages = [HumanMessage(question)]
        for _ in range(MAX_TURNS):
            reply = model.invoke(messages)
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content
            for call in reply.tool_calls:
                try:
                    result = tools_by_name[call["name"]](**call["args"])
                except Exception as exc:  # report the failure to the model
                    result = f"error: {exc}"
                messages.append(ToolMessage(result, tool_call_id=call["id"]))
        return "Sorry, I couldn't finish that request."

    return run


def answer(question: str) -> str:
    return build_agent()(question)
