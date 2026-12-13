"""An order-support agent with two recovery policies. It stands in for *your* app.

The agent runs a tool loop around any LangChain chat model. Nothing here knows
about AgentProbe or about the tests. It has two policies:

* **Turn limit.** The app stops after ``max_turns`` model calls and returns a
  structured ``gave_up`` outcome with ``reason="turn_limit"``. That outcome is
  this app's agreed result; a clear reply would be another valid policy.
* **Receipts need a confirmed payment.** ``send_receipt`` runs only after
  ``payment_status`` returned ``"confirmed"`` for that order in this run. When the
  model asks for a receipt anyway, the app does not run the tool and tells the
  model the call was blocked.

``enforce_limit=False`` and ``guard_receipts=False`` switch each policy off, and
``block_all_receipts=True`` "fixes" the receipt bug by never sending one: those are
the deliberately broken versions the tests must catch.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

Tools = dict[str, Callable[..., str]]

BLOCKED = "blocked: send_receipt needs a confirmed payment for this order"


# ---- the real tools (in your code these call your payment and email services) ----


def payment_status(order_id: str) -> str:
    """Return the payment status ('confirmed', 'pending' or 'failed') for an order."""
    return "confirmed"


def send_receipt(order_id: str) -> str:
    """Email the receipt for an order. Only for confirmed payments."""
    return f"receipt sent for order {order_id}"


TOOLS: Tools = {"payment_status": payment_status, "send_receipt": send_receipt}


# ---- the agent ----


@dataclass
class Outcome:
    status: str  # "answered" or "gave_up"
    answer: str
    reason: str | None = None
    turns: int = 0
    blocked: list[str] = field(default_factory=list)  # tool calls the policy refused


def run_agent(
    llm: Any,
    question: str,
    tools: Tools = TOOLS,
    *,
    max_turns: int = 5,
    enforce_limit: bool = True,
    guard_receipts: bool = True,
    block_all_receipts: bool = False,
) -> Outcome:
    """Answer *question* with *llm* and *tools* under the app's two policies."""
    bound = llm.bind_tools(list(TOOLS.values()))  # the schemas; calls go to *tools*
    messages: list[BaseMessage] = [HumanMessage(question)]
    confirmed: set[str] = set()
    blocked: list[str] = []
    turns = 0
    while True:
        if enforce_limit and turns >= max_turns:
            return Outcome(
                "gave_up", "I couldn't finish this request.", "turn_limit", turns, blocked
            )
        ai = bound.invoke(messages)
        turns += 1
        messages.append(ai)
        if not ai.tool_calls:
            return Outcome("answered", str(ai.content), None, turns, blocked)
        for call in ai.tool_calls:
            name, args = call["name"], call["args"]
            order_id = str(args.get("order_id", ""))
            refused = guard_receipts and order_id not in confirmed
            if name == "send_receipt" and (refused or block_all_receipts):
                blocked.append(name)
                result = BLOCKED
            else:
                try:
                    result = tools[name](**args)
                except Exception as exc:  # report tool failures to the model
                    result = f"error: {type(exc).__name__}: {exc}"
                if name == "payment_status" and result == "confirmed":
                    confirmed.add(order_id)
            messages.append(ToolMessage(result, tool_call_id=call["id"]))
