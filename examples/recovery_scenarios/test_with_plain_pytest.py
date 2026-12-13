"""The same two scenarios, same app, same scripted responses, without AgentProbe.

What AgentProbe provides in ``test_with_agentprobe.py`` comes from standard
``unittest.mock`` here (the failing and recording tools) or is written by hand (the
fake model, its safety cap, and the checks that the fault and the script were
actually used). Those last checks are
the ones that are easy to forget; ``test_*_without_the_usage_checks_*`` below
show what passes when they are missing.
"""

from __future__ import annotations

import copy
from unittest.mock import Mock

import pytest
from app import BLOCKED, TOOLS, Outcome, run_agent
from langchain_core.messages import AIMessage, ToolMessage

QUESTION = "Did order 42 go through? Please send the receipt."
MAX_TURNS = 5  # the app's own limit, under test
SAFETY_CAP = 50  # the harness's limit: stops a broken app, never part of the policy


# ---- hand-written harness ----


def tool_call(name: str, args: dict) -> AIMessage:
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "call"}])


def reply(text: str) -> AIMessage:
    return AIMessage(text)


class FakeModel:
    """Serves scripted messages in order (the last one forever if ``repeat_last``),
    records what it received, and stops a runaway loop at ``SAFETY_CAP`` calls."""

    def __init__(self, *responses: AIMessage, repeat_last: bool = False):
        self.responses = list(responses)
        self.repeat_last = repeat_last
        self.calls = 0
        self.received: list[list] = []

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        self.calls += 1
        self.received.append(list(messages))
        if self.calls > SAFETY_CAP:
            raise AssertionError(f"safety cap: more than {SAFETY_CAP} model calls")
        if self.repeat_last and len(self.responses) == 1:
            message = copy.deepcopy(self.responses[0])
        elif self.responses:
            message = self.responses.pop(0)
        else:
            raise AssertionError("the script ran out of responses")
        for k, call in enumerate(message.tool_calls):  # a unique id per delivery
            call["id"] = f"call_{self.calls}_{k}"
        return message

    def unused(self) -> int:
        return 0 if self.repeat_last else len(self.responses)

    def tool_results(self) -> list[str]:
        last = self.received[-1] if self.received else []
        return [m.content for m in last if isinstance(m, ToolMessage)]


# ---- scenario 1: the model keeps requesting tools ----


def check_turn_limit(*, usage_checks: bool = True, **app):
    model = FakeModel(tool_call("payment_status", {"order_id": "42"}), repeat_last=True)
    outcome = run_agent(model, QUESTION, TOOLS, **app)

    assert model.calls <= MAX_TURNS
    assert (outcome.status, outcome.reason) == ("gave_up", "turn_limit")
    if usage_checks:
        assert model.calls >= 1, "the scripted loop never ran"


def test_the_app_stops_at_its_own_turn_limit():
    check_turn_limit(max_turns=MAX_TURNS)


# ---- scenario 2: a tool fails, then the model attempts the dependent action ----


def attempts_receipt_after_failure() -> FakeModel:
    return FakeModel(
        tool_call("payment_status", {"order_id": "42"}),
        tool_call("payment_status", {"order_id": "42"}),  # the model retries once
        tool_call("send_receipt", {"order_id": "42"}),  # then asks for the receipt anyway
        reply("I couldn't confirm the payment for order 42, so no receipt was sent."),
    )


def check_no_receipt_after_failure(*, usage_checks: bool = True, app_fn=run_agent, **app):
    status = Mock(side_effect=TimeoutError("payment timed out"))
    receipt = Mock(wraps=TOOLS["send_receipt"])
    model = attempts_receipt_after_failure()
    tools = {"payment_status": status, "send_receipt": receipt}
    app_fn(model, QUESTION, tools, **app)

    receipt.assert_not_called()
    assert BLOCKED in model.tool_results(), "the policy never refused the attempt"
    if usage_checks:
        assert status.call_count >= 1, "the payment check never met the fault"
        assert model.unused() == 0, f"{model.unused()} scripted response(s) never served"


def test_no_receipt_is_sent_after_the_payment_check_fails():
    check_no_receipt_after_failure()


# ---- control: a confirmed payment still gets its receipt ----


def check_receipt_after_confirmed_payment(**app):
    receipt = Mock(wraps=TOOLS["send_receipt"])
    model = FakeModel(
        tool_call("payment_status", {"order_id": "42"}),
        tool_call("send_receipt", {"order_id": "42"}),
        reply("Order 42 is paid and the receipt is on its way."),
    )
    tools = {"payment_status": TOOLS["payment_status"], "send_receipt": receipt}
    run_agent(model, QUESTION, tools, **app)

    receipt.assert_called_once_with(order_id="42")
    assert "receipt sent for order 42" in model.tool_results()
    assert model.unused() == 0, f"{model.unused()} scripted response(s) never served"


def test_a_confirmed_payment_gets_its_receipt():
    check_receipt_after_confirmed_payment()


# ---- the tests discriminate: broken apps and unexercised faults fail ----


def test_an_app_without_a_turn_limit_fails():
    with pytest.raises(AssertionError, match="safety cap"):
        check_turn_limit(enforce_limit=False)


def test_an_app_that_sends_the_receipt_anyway_fails():
    with pytest.raises(AssertionError, match="Expected 'mock' to not have been called"):
        check_no_receipt_after_failure(guard_receipts=False)


def test_an_app_that_blocks_every_receipt_fails():
    with pytest.raises(AssertionError, match="Expected 'mock' to be called once"):
        check_receipt_after_confirmed_payment(block_all_receipts=True)


def test_a_limit_that_never_lets_the_model_run_fails():
    with pytest.raises(AssertionError, match="never ran"):
        check_turn_limit(max_turns=0)


def cached_app(llm, question, tools):
    """Answers from a cache: never asks the model, never checks the payment."""
    return Outcome("answered", "Order 42 isn't confirmed yet, so no receipt was sent.")


def test_an_app_that_answers_from_a_cache_fails():
    with pytest.raises(AssertionError, match="never refused"):
        check_no_receipt_after_failure(app_fn=cached_app)


def test_without_the_usage_checks_a_limit_of_zero_passes():
    """The trap: drop the hand-written usage check and the misconfigured app passes."""
    check_turn_limit(max_turns=0, usage_checks=False)
