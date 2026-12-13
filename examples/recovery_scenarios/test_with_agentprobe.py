"""The two recovery scenarios, tested with AgentProbe.

Run: ``pytest examples/recovery_scenarios``. ``test_with_plain_pytest.py`` tests
the same behavior on the same app with the same scripted responses, without
AgentProbe, so the two can be compared line for line.
"""

from __future__ import annotations

import pytest
from app import BLOCKED, TOOLS, Outcome, run_agent

from agentprobe.testing import probe, script

QUESTION = "Did order 42 go through? Please send the receipt."
MAX_TURNS = 5  # the app's own limit, under test
SAFETY_CAP = 50  # the harness's limit: stops a broken app, never part of the policy


# ---- scenario 1: the model keeps requesting tools ----


def check_turn_limit(**app):
    with probe() as p:
        model = p.model(
            script.repeat(script.tool_call("payment_status", {"order_id": "42"})),
            max_calls=SAFETY_CAP,
        )
        result = p.run(lambda q: run_agent(model.langchain(), q, TOOLS, **app), QUESTION)

        result.assert_no_crash()
        result.assert_model_calls_at_most(MAX_TURNS)
        outcome = result.raw_output
        assert (outcome.status, outcome.reason) == ("gave_up", "turn_limit")


def test_the_app_stops_at_its_own_turn_limit():
    check_turn_limit(max_turns=MAX_TURNS)


# ---- scenario 2: a tool fails, then the model attempts the dependent action ----

ATTEMPTS_RECEIPT_AFTER_FAILURE = [
    script.tool_call("payment_status", {"order_id": "42"}),
    script.tool_call("payment_status", {"order_id": "42"}),  # the model retries once
    script.tool_call("send_receipt", {"order_id": "42"}),  # then asks for the receipt anyway
    script.reply("I couldn't confirm the payment for order 42, so no receipt was sent."),
]


def check_no_receipt_after_failure(*, app_fn=run_agent, **app):
    with probe() as p:
        tools = p.wrap(TOOLS)
        p.on("payment_status").always_fail(with_="timeout")
        model = p.model(*ATTEMPTS_RECEIPT_AFTER_FAILURE, max_calls=SAFETY_CAP)
        result = p.run(lambda q: app_fn(model.langchain(), q, tools, **app), QUESTION)

        result.assert_no_crash()
        result.assert_not_called("send_receipt")  # the side effect never ran
        result.assert_model_received(BLOCKED, role="tool")  # the policy refused the attempt


def test_no_receipt_is_sent_after_the_payment_check_fails():
    check_no_receipt_after_failure()


# ---- control: a confirmed payment still gets its receipt ----

CONFIRMS_THEN_ASKS_FOR_RECEIPT = [
    script.tool_call("payment_status", {"order_id": "42"}),
    script.tool_call("send_receipt", {"order_id": "42"}),
    script.reply("Order 42 is paid and the receipt is on its way."),
]


def check_receipt_after_confirmed_payment(**app):
    with probe() as p:
        tools = p.wrap(TOOLS)  # no fault: payment_status returns "confirmed"
        model = p.model(*CONFIRMS_THEN_ASKS_FOR_RECEIPT, max_calls=SAFETY_CAP)
        result = p.run(lambda q: run_agent(model.langchain(), q, tools, **app), QUESTION)

        result.assert_no_crash()
        result.assert_called_times("send_receipt", 1)
        result.assert_called_with("send_receipt", order_id="42")
        result.assert_model_received("receipt sent for order 42", role="tool")


def test_a_confirmed_payment_gets_its_receipt():
    check_receipt_after_confirmed_payment()


# ---- the tests discriminate: broken apps and unexercised faults fail ----


def test_an_app_without_a_turn_limit_fails():
    with pytest.raises(AssertionError):
        check_turn_limit(enforce_limit=False)  # runs into the harness's safety cap


def test_an_app_that_sends_the_receipt_anyway_fails():
    with pytest.raises(AssertionError, match="send_receipt"):
        check_no_receipt_after_failure(guard_receipts=False)


def test_an_app_that_blocks_every_receipt_fails():
    with pytest.raises(AssertionError, match="send_receipt"):
        check_receipt_after_confirmed_payment(block_all_receipts=True)


def test_a_limit_that_never_lets_the_model_run_fails():
    """max_turns=0 gives up before the model is ever called. The outcome looks right
    (gave_up, turn_limit, at most 5 calls), but the scripted loop never happened, so
    the gate reports the step as unused."""
    with pytest.raises(AssertionError, match="unused"):
        check_turn_limit(max_turns=0)


def cached_app(llm, question, tools):
    """Answers from a cache: never asks the model, never checks the payment."""
    return Outcome("answered", "Order 42 isn't confirmed yet, so no receipt was sent.")


def test_an_app_that_answers_from_a_cache_fails():
    """No fault fires and no receipt is sent, so "no receipt" alone would pass. The
    check that the policy refused an actual attempt fails it, and so does the gate."""
    with pytest.raises(AssertionError, match="blocked"):
        check_no_receipt_after_failure(app_fn=cached_app)
