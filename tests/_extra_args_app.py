"""A test app whose framework adds a ``thought`` field to every tool schema and strips it
before calling the tool (the pattern #288 is about)."""

from __future__ import annotations

import json
import sys

from langchain_core.messages import HumanMessage, ToolMessage

from tests.test_intercept import ProviderModel

REAL_RUNS: list[str] = []


def lookup_order(order_id: str) -> str:
    REAL_RUNS.append(order_id)
    return f"Order {order_id}: shipped."


TOOLS = {"lookup_order": lookup_order}
_me = sys.modules[__name__]


def _schema(extra: str = "thought") -> dict:
    return {
        "type": "function",
        "function": {
            "name": "lookup_order",
            "description": "Look up an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    extra: {"type": "string", "description": "Why you call this tool."},
                    "order_id": {"type": "string"},
                },
                "required": [extra, "order_id"],
            },
        },
    }


def _run(question: str, extra: str) -> str:
    model = ProviderModel().bind_tools([_schema(extra)])
    messages: list = [HumanMessage(question)]
    for _ in range(6):
        reply = model.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content) or "Sorry, no answer."
        for c in reply.tool_calls:
            args = {k: v for k, v in c["args"].items() if k != extra}  # the framework strips it
            try:
                out = _me.TOOLS[c["name"]](**args)
            except Exception as exc:  # noqa: BLE001
                out = json.dumps({"error": type(exc).__name__})
            messages.append(ToolMessage(str(out), tool_call_id=c["id"]))
    return "Sorry, too many steps."


def chat(question: str) -> str:
    return _run(question, "thought")


def chat_reasoning(question: str) -> str:
    return _run(question, "reasoning")
