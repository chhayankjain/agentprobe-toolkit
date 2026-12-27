"""``script.tool_call(..., text=)``: a scripted tool call that carries the model's text (#286)."""

from __future__ import annotations

import json
import urllib.request
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from agentprobe.testing import ProbeError, probe, script


def lookup(order_id: str) -> str:
    return f"order {order_id}: shipped"


def narrating_agent(llm: Any, question: str) -> str:
    """Shows the model's narration if the follow-up turn is empty (the bug class)."""
    bound = llm.bind_tools([lookup])
    messages: list[Any] = [HumanMessage(question)]
    narration = ""
    for _ in range(5):
        ai = bound.invoke(messages)
        messages.append(ai)
        if not ai.tool_calls:
            return str(ai.content) or narration
        narration = str(ai.content)
        for c in ai.tool_calls:
            messages.append(ToolMessage(lookup(**c["args"]), tool_call_id=c["id"]))
    return narration


def test_langchain_gets_the_text_with_the_call() -> None:
    with probe() as p:
        m = p.model(
            script.tool_call("lookup", {"order_id": "42"}, text="Let me check that order."),
            script.reply(""),
        )
        r = p.run(lambda q: narrating_agent(m.langchain(), q), "Where is 42?")
    assert r.answer == "Let me check that order."
    first = m.calls[0]
    assert first.returned_content == "Let me check that order."
    assert [c["name"] for c in first.returned_tool_calls] == ["lookup"]


def test_tool_calls_text_and_description() -> None:
    step = script.tool_calls(
        script.tool_call("lookup", {"order_id": "1"}),
        script.tool_call("lookup", {"order_id": "2"}),
        text="Checking both.",
    )
    assert step.text == "Checking both."
    assert step.describe().endswith("with text 'Checking both.'")
    assert script.repeat(step, 2).text == "Checking both."


def test_without_text_nothing_changes() -> None:
    assert script.tool_call("lookup", {"order_id": "1"}).text == ""
    with probe() as p:
        m = p.model(script.tool_call("lookup", {"order_id": "42"}), script.reply("Shipped."))
        p.run(lambda q: narrating_agent(m.langchain(), q), "Where is 42?")
    assert m.calls[0].returned_content == ""


@pytest.mark.parametrize("bad", [None, 3, b"x"])
def test_text_must_be_a_string(bad: Any) -> None:
    with pytest.raises(ProbeError, match="text must be a string"):
        script.tool_call("lookup", {"order_id": "1"}, text=bad)
    with pytest.raises(ProbeError, match="text must be a string"):
        script.tool_calls(script.tool_call("lookup", {"order_id": "1"}), text=bad)


def test_text_inside_tool_calls_goes_on_the_outer_step() -> None:
    with pytest.raises(ProbeError, match="tool_calls\\(..., text=\\)"):
        script.tool_calls(script.tool_call("lookup", {"order_id": "1"}, text="hi"))


def test_server_sends_text_with_tool_calls() -> None:
    with probe() as p:
        m = p.model(script.tool_call("lookup", {"order_id": "42"}, text="One moment."))
        with m.serve() as s:
            body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            req = urllib.request.Request(
                s.base_url + "/chat/completions",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                out = json.loads(resp.read())
    msg = out["choices"][0]["message"]
    assert msg["content"] == "One moment."
    assert msg["tool_calls"][0]["function"]["name"] == "lookup"
    assert out["choices"][0]["finish_reason"] == "tool_calls"
