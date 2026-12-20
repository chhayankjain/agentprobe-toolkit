"""Scripted tool-call arguments computed from earlier tool results (#205).

A value the app creates during the run (an approval ID) can be passed to a later scripted
call. Anything that can't be computed rejects the request and fails the gate: nothing is
ever sent with guessed arguments.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from agentprobe.testing import (  # noqa: E402
    ComputedArgumentsFailed,
    ProbeError,
    probe,
    script,
)
from tests.test_scripted_model import USER, gate_failures, post  # noqa: E402

PLACED: list[str] = []


def propose(item: str) -> str:
    """Propose an order; the app creates the approval ID."""
    return json.dumps({"approval_id": f"appr-{uuid.uuid4().hex[:8]}", "item": item})


def place(approval_id: str) -> str:
    """Place an approved order."""
    PLACED.append(approval_id)
    return f"placed {approval_id}"


TOOLS = {"propose": propose, "place": place}


def agent(llm: Any, question: str, *, catch: bool = False) -> str:
    bound = llm.bind_tools(list(TOOLS.values()))
    messages: list[Any] = [HumanMessage(question)]
    for _ in range(6):
        try:
            ai = bound.invoke(messages)
        except ComputedArgumentsFailed:
            if catch:
                return "sorry"
            raise
        messages.append(ai)
        if not ai.tool_calls:
            return str(ai.content)
        for c in ai.tool_calls:
            result = TOOLS[c["name"]](**c["args"])
            messages.append(ToolMessage(result, tool_call_id=c["id"]))
    return "stopped"


def _approval(seen: script.Seen) -> dict[str, Any]:
    return {"approval_id": seen.tool_json("propose")["approval_id"]}


def test_a_computed_argument_carries_the_value_the_app_created():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
            script.reply("Ordered."),
        )
        assert agent(m.langchain(), "Order a lamp") == "Ordered."

    (placed,) = PLACED
    assert placed.startswith("appr-")
    record = m.calls[1]
    assert record.step_description == "tool call place(<computed>)"
    # The record keeps the arguments actually sent.
    assert record.returned_tool_calls[0]["args"] == {"approval_id": placed}


def test_the_http_front_end_computes_from_a_tool_message_without_a_name():
    # OpenAI tool messages carry only the tool-call ID; the name comes from the call
    # this model returned under that ID.
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
        )
        with m.serve() as s:
            _, first = post(s.base_url, USER)
            call = first["choices"][0]["message"]["tool_calls"][0]
            follow = {
                "model": "m",
                "messages": [
                    *USER["messages"],
                    first["choices"][0]["message"],
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": json.dumps({"approval_id": "appr-1234"}),
                    },
                ],
            }
            status, second = post(s.base_url, follow)
    assert status == 200
    sent = second["choices"][0]["message"]["tool_calls"][0]
    assert sent["function"]["name"] == "place"
    assert json.loads(sent["function"]["arguments"]) == {"approval_id": "appr-1234"}


def test_a_repeated_computed_step_reads_the_latest_result_each_time():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", _approval),
            script.tool_call("propose", {"item": "desk"}),
            script.tool_call("place", _approval),
            script.reply("Both ordered."),
        )
        agent(m.langchain(), "Order a lamp and a desk")
    assert len(PLACED) == 2 and PLACED[0] != PLACED[1]


@pytest.mark.parametrize(
    ("compute", "reason"),
    [
        (lambda seen: {"approval_id": seen.tool_json("quote")["id"]}, "hasn't received a result"),
        (lambda seen: ["not", "a", "dict"], "must be computed as a dict, got list"),
        (lambda seen: {"when": object()}, "aren't JSON-serializable"),
        (lambda seen: {"value": float("nan")}, "aren't JSON-serializable"),
        (lambda seen: {"value": float("inf")}, "aren't JSON-serializable"),
        (lambda seen: {"nested": {"values": [1.0, float("-inf")]}}, "aren't JSON-serializable"),
        (lambda seen: seen.tool_json("place"), "isn't JSON"),
    ],
    ids=[
        "missing-result",
        "not-a-dict",
        "not-json-serializable",
        "nan",
        "infinity",
        "nested-infinity",
        "result-not-json",
    ],
)
def test_arguments_that_cant_be_computed_reject_the_request_and_fail_the_gate(compute, reason):
    PLACED.clear()
    with probe(enforce=False) as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", {"approval_id": "fixed"}),
            script.tool_call("place", compute),
            script.reply("Done."),
        )
        # The agent catches the rejection and answers anyway: the gate still fails.
        assert agent(m.langchain(), "Order a lamp", catch=True) == "sorry"

    assert PLACED == ["fixed"], "nothing may be sent with guessed arguments"
    rejected = m.calls[-1]
    assert rejected.outcome == "args_failed"
    assert reason in (rejected.detail or "")
    assert rejected.returned_tool_calls == []
    failures = gate_failures(p)
    assert any(reason in f for f in failures), failures
    assert any("unused" in f for f in failures), failures


def test_seen_messages_are_a_copy():
    def mutate(seen: script.Seen) -> dict[str, Any]:
        seen.messages[0]["content"] = "changed"
        return {"approval_id": seen.tool_json("propose")["approval_id"]}

    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_call("place", mutate),
            script.reply("Ordered."),
        )
        agent(m.langchain(), "Order a lamp")
    assert m.calls[1].messages[0]["content"] == "Order a lamp"


def test_a_computed_call_can_sit_beside_fixed_ones_in_one_response():
    PLACED.clear()
    with probe() as p:
        m = p.model(
            script.tool_call("propose", {"item": "lamp"}),
            script.tool_calls(
                script.tool_call("place", _approval),
                script.tool_call("place", {"approval_id": "fixed"}),
            ),
            script.reply("Ordered."),
        )
        agent(m.langchain(), "Order a lamp")
    assert PLACED[0].startswith("appr-") and PLACED[1] == "fixed"


def test_computed_args_and_raw_args_are_exclusive():
    with pytest.raises(ProbeError, match="args or raw_args, not both"):
        script.tool_call("place", _approval, raw_args="{}")
