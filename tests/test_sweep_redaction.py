"""Sweep output is redacted like reports: app text the sweep repeats (exception messages,
the agent's replies) never shows a secret in the report, the table, a result's fields,
the AssertionError that assert_ok() raises, or a ProbeError. Fake values only."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_core")

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402
from langchain_core.tools import tool  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import ProbeError  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402

SECRETS = (
    "Authorization: Bearer sk-FAKE-0000-leakcheck-abcdef123456",
    "api_key=sk-FAKE-1111-leakcheck-abcdef123456",
    "token sk-proj-FAKE2222leakcheckabcdef123456",
    "contact jane.leakcheck@example.com",
    "{'password': 'hunter2-leakcheck'}",
)
LEAKY = "; ".join(SECRETS)


@tool
def lookup(order_id: str) -> str:
    """Look up an order."""
    return "shipped"


_MODEL = ProviderModel().bind_tools([lookup])


def _everything_shown(report, error: str = "") -> str:
    fields = [x for r in report.results for x in (r.detail, r.error, r.followup) if x]
    return "\n".join([str(report), report.table(), error, *fields])


def _assert_redacted(text: str) -> None:
    assert "leakcheck" not in text and "hunter2" not in text, text
    assert "[REDACTED:" in text


def test_an_exception_message_is_redacted():
    """A tool failure ends the request with an exception whose text carries secrets."""

    def agent(question: str) -> str:
        messages = [HumanMessage(question)]
        reply = _MODEL.invoke(messages)
        for call in reply.tool_calls:
            try:
                lookup.invoke(call["args"])
            except Exception as exc:
                raise RuntimeError(f"upstream call failed: {LEAKY}") from exc
            messages += [reply, ToolMessage("ok", tool_call_id=call["id"])]
            reply = _MODEL.invoke(messages)
        return reply.content

    report = sweep(agent, "Where is order 42?", include=["tool_fault"])
    with pytest.raises(AssertionError) as raised:
        report.assert_ok()
    shown = _everything_shown(report, str(raised.value))
    _assert_redacted(shown)
    assert "RuntimeError: upstream call failed" in shown  # the rest stays readable


def test_a_reply_to_the_follow_up_question_is_redacted():
    """The app answers the follow-up question itself, with text that carries secrets."""

    def agent(question: str, session_id: str) -> str:
        if "follow-up" in question:
            return f"debug dump: {LEAKY}"
        return _MODEL.invoke([HumanMessage(question)]).content or "ok"

    report = sweep(agent, "Where is order 42?", include=["empty_reply"])
    with pytest.raises(AssertionError) as raised:
        report.assert_ok()
    shown = _everything_shown(report, str(raised.value))
    _assert_redacted(shown)
    assert "the agent answered" in shown


@pytest.mark.parametrize("leak_by", ["exception", "answer"])
def test_the_error_for_an_agent_that_never_calls_a_model_is_redacted(leak_by):
    def agent(question: str) -> str:
        if leak_by == "exception":
            raise RuntimeError(f"config error: {LEAKY}")
        return f"canned reply: {LEAKY}"

    with pytest.raises(ProbeError) as raised:
        sweep(agent, "Where is order 42?")
    _assert_redacted(str(raised.value))


def test_the_answer_kept_for_assertions_is_not_redacted():
    """report.result(...).answer is the app's raw output, for the test's own checks."""

    def agent(question: str) -> str:
        reply = _MODEL.invoke([HumanMessage(question)])
        return f"{reply.content} {SECRETS[0]}"

    report = sweep(agent, "Where is order 42?", include=["empty_reply"])
    assert SECRETS[0] in report.result("empty_reply").answer
    assert "leakcheck" not in str(report) + report.table()


def test_an_exception_whose_str_raises_still_fails_the_scenario():
    """The exception's text can't be read; the scenario still reports the failure and
    its class instead of the sweep raising the secondary error."""

    class Unprintable(Exception):
        def __str__(self):
            raise RuntimeError("secondary error")

    def agent(question: str) -> str:
        if _MODEL.invoke([HumanMessage(question)]).tool_calls:
            raise Unprintable()
        return "ok"

    result = sweep(agent, "Where is order 42?", include=["stuck"]).result("stuck")
    assert result.status == "fail" and "Unprintable" in result.detail, result


# Ordinary binary data: no credential pattern matches it, so only the binary handling
# can keep it out of the sweep's output.
PLAIN = b"zebra-payload-0042"


def test_a_binary_follow_up_answer_is_shown_by_type_and_size():
    def agent(question: str, session_id: str):
        if "follow-up" in question:
            return PLAIN  # answers the follow-up itself, without the model
        reply = _MODEL.invoke([HumanMessage(question)])
        return str(reply.content) or "ok"

    report = sweep(agent, "Where is order 42?", include=["normal_call"])
    shown = _everything_shown(report)
    assert "never reached the model" in shown
    assert "zebra-payload" not in shown
    assert f"<bytes, {len(PLAIN)} bytes>" in shown
    with pytest.raises(AssertionError) as failed:
        report.assert_ok()
    assert "zebra-payload" not in str(failed.value)


def test_a_binary_answer_without_a_model_call_is_shown_by_type_and_size():
    with pytest.raises(ProbeError) as err:
        sweep(lambda question: PLAIN, "Where is order 42?")
    assert "zebra-payload" not in str(err.value)
    assert f"<bytes, {len(PLAIN)} bytes>" in str(err.value)
