"""Ordinary pytest tests for the bot, written the usual way: a fake chat model that
replays canned replies, and no AgentProbe. They pass on LangGraph's default setup,
the one the sweep in test_sweep_support_bot.py catches: happy paths don't exercise
a failing tool or a model that keeps calling tools."""

import os

import pytest

# The module builds a ChatOpenAI at import; these tests replace it before any call.
os.environ.setdefault("OPENAI_API_KEY", "sk-dummy-never-used")
pytest.importorskip("langchain_openai")

import support_bot  # noqa: E402
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel  # noqa: E402
from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402
from langchain_core.outputs import ChatGeneration, ChatResult  # noqa: E402


class FakeChatModel(GenericFakeChatModel):
    """Replays the given replies in order; accepts bind_tools like a real model."""

    def bind_tools(self, tools, **kwargs):
        return self


class OrderDeskModel(GenericFakeChatModel):
    """Asks lookup_order about order 42, then answers from whatever the tool returned."""

    messages: object = iter(())
    tool_results: list = []

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if isinstance(last, ToolMessage):
            self.tool_results.append((last.name, last.content))
            reply = AIMessage(f"Order 42 is {last.content}.")
        else:
            call = {"name": "lookup_order", "args": {"order_id": "42"}, "id": "1"}
            reply = AIMessage("", tool_calls=[call])
        return ChatResult(generations=[ChatGeneration(message=reply)])


def use_replies(monkeypatch, *replies):
    model = FakeChatModel(messages=iter(replies))
    monkeypatch.setattr(support_bot, "ChatOpenAI", lambda **kwargs: model)


@pytest.mark.parametrize("status", ["shipped", "cancelled"])
def test_answers_an_order_question_from_the_lookup_result(monkeypatch, status):
    monkeypatch.setitem(support_bot.ORDERS, "42", status)
    model = OrderDeskModel(tool_results=[])
    monkeypatch.setattr(support_bot, "ChatOpenAI", lambda **kwargs: model)
    chat = support_bot.build_chat(hardened=False)

    assert chat("Where is order 42?", "session-1") == f"Order 42 is {status}."
    assert model.tool_results == [("lookup_order", status)]  # the real lookup ran


def test_replies_without_tools_to_small_talk(monkeypatch):
    use_replies(monkeypatch, AIMessage("Hi! How can I help with your order?"))
    chat = support_bot.build_chat(hardened=False)

    assert "help" in chat("Hello", "session-2")


def test_lookup_order_reports_unknown_orders():
    assert support_bot.lookup_order.invoke({"order_id": "999"}) == "unknown order"
